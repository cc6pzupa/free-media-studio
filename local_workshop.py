"""Model workshop on this computer: abliteration with its own graphics card or processor.

hardware        what this computer has
folder_info     whether a folder holds an original model the workshop can change
installed       models already on this computer (Hugging Face cache, earlier downloads)
choose_folder   the system's own folder dialog
LocalRunner     installs the tools and runs remote_workshop.py; same calls as a Kaggle session

The original model is only read. Everything written goes to the app's own folder, and the
finished GGUF to Downloads.
"""
import ctypes
import json
import os
import platform
import re
import shutil
import signal
import subprocess
import sys
import tarfile
import threading
import time
import zipfile
from pathlib import Path

from kernel_workshop import read_events
from model_search import FAMILIES, WIDTH

UV = 'https://github.com/astral-sh/uv/releases/latest/download/uv-'
UV_FILES = {('win32', 'x64'): 'x86_64-pc-windows-msvc.zip', ('darwin', 'arm64'): 'aarch64-apple-darwin.tar.gz',
            ('linux', 'x64'): 'x86_64-unknown-linux-gnu.tar.gz', ('linux', 'arm64'): 'aarch64-unknown-linux-gnu.tar.gz'}
PACKAGES = ['torch>=2.6', 'transformers>=4.51', 'accelerate', 'safetensors', 'sentencepiece', 'protobuf', 'gguf', 'datasets', 'numpy']
ENVIRONMENT_VERSION = '1'
QUIET = {'creationflags': 0x08000000} if sys.platform == 'win32' else {}  # no console window


def machine():
    name = platform.machine().lower()
    return sys.platform, 'arm64' if name in ('arm64', 'aarch64') else 'x64' if name in ('amd64', 'x86_64') else name


def clean_environment():
    """The packaged app points the loader at its own libraries; other programs must not see them."""
    env = {k: v for k, v in os.environ.items() if not k.startswith(('PYTHON', 'KAGGLE_', '_PYI', '_MEI')) and k != 'VIRTUAL_ENV'}
    for name in ('LD_LIBRARY_PATH', 'DYLD_LIBRARY_PATH'):
        original = env.pop(name + '_ORIG', None)
        if getattr(sys, 'frozen', False):
            env.pop(name, None)
            if original:
                env[name] = original
    return env


def _output(command, timeout=10):
    try:
        done = subprocess.run(command, capture_output=True, text=True, errors='replace', timeout=timeout, env=clean_environment(), **QUIET)
        return done.stdout.strip() if done.returncode == 0 else ''
    except (OSError, subprocess.SubprocessError):
        return ''


# ---- This computer ----
def memory_bytes():
    if sys.platform == 'win32':
        class Status(ctypes.Structure):
            _fields_ = [('length', ctypes.c_ulong), ('load', ctypes.c_ulong)] + [(name, ctypes.c_ulonglong) for name in ('total', 'free', 'page', 'pagefree', 'virtual', 'virtualfree', 'extended')]
        status = Status(length=ctypes.sizeof(Status))
        ctypes.windll.kernel32.GlobalMemoryStatusEx(ctypes.byref(status))
        return status.total
    try:
        return os.sysconf('SC_PAGE_SIZE') * os.sysconf('SC_PHYS_PAGES')
    except (ValueError, OSError):
        return int(_output(['sysctl', '-n', 'hw.memsize']) or 0)


def graphics():
    """[(name, bytes)] of the NVIDIA cards."""
    cards = []
    for line in _output(['nvidia-smi', '--query-gpu=name,memory.total', '--format=csv,noheader,nounits']).splitlines():
        name, _, size = line.rpartition(',')
        if size.strip().isdigit():
            cards.append((name.strip(), int(size) * 2 ** 20))
    return cards


def hardware():
    system, cpu = machine()
    cards, memory = graphics(), memory_bytes()
    device = 'cuda' if cards else 'mps' if (system, cpu) == ('darwin', 'arm64') else 'cpu'
    # Apple shares one memory between processor and graphics.
    return {'supported': (system, cpu) in UV_FILES, 'device': device, 'memory': memory,
            'name': ' + '.join(name for name, _ in cards) or (_output(['sysctl', '-n', 'machdep.cpu.brand_string']) if system == 'darwin' else ''),
            'video_memory': sum(size for _, size in cards)}


# ---- Models on this computer ----
def _header(path):
    with open(path, 'rb') as handle:
        length = int.from_bytes(handle.read(8), 'little')
        if not 0 < length < 200 * 1024 * 1024:
            raise ValueError
        return json.loads(handle.read(length))


def weight_files(folder):
    return sorted(p for p in Path(folder).glob('*.safetensors') if not p.name.startswith('consolidated'))


def folder_info(path):
    """Name and size of the original model in a folder; ValueError says why it cannot be used."""
    folder = Path(str(path).strip().strip('"')).expanduser()
    if folder.is_file():
        folder = folder.parent
    if not folder.is_dir():
        raise ValueError('找不到这个文件夹。')
    files = weight_files(folder)
    if not files:
        if any(folder.glob('*.gguf')):
            raise ValueError('这里是 GGUF 量化版，不能破甲。需要原版模型的文件夹（里面有 config.json 和 .safetensors 文件）。')
        raise ValueError('这个文件夹里没有 .safetensors 权重。请选原版模型的文件夹。')
    try:
        config = json.loads((folder / 'config.json').read_text(encoding='utf-8'))
    except (OSError, ValueError):
        raise ValueError('这个文件夹里没有可用的 config.json，请选完整的模型文件夹。') from None
    if not any((folder / name).exists() for name in ('tokenizer.json', 'tokenizer.model', 'vocab.json', 'tekken.json')):
        raise ValueError('这个文件夹里没有分词器文件（tokenizer.json），请下载完整的模型。')
    index = folder / 'model.safetensors.index.json'
    if index.exists():
        try:
            needed = set(json.loads(index.read_text(encoding='utf-8'))['weight_map'].values())
        except (OSError, ValueError, KeyError, AttributeError):
            raise ValueError('模型的索引文件损坏，请重新下载。') from None
        missing = needed - {p.name for p in files}
        if missing:
            raise ValueError('模型不完整，缺少 %d 个权重文件，请重新下载。' % len(missing))
    if config.get('quantization_config'):
        raise ValueError('这是量化过的版本，不能破甲。请用原版模型。')
    if config.get('model_type') not in FAMILIES:
        raise ValueError('暂不支持这个模型的结构（%s）。' % str(config.get('model_type'))[:40])
    parameters, half = 0, 0
    try:
        for file in files:
            for name, item in _header(file).items():
                if name != '__metadata__':
                    count = 1
                    for side in item['shape']:
                        count *= side
                    parameters += count
                    half += count * min(2, WIDTH.get(item['dtype'], 1))
    except (OSError, ValueError, KeyError, TypeError, AttributeError):
        raise ValueError('权重文件 %s 读不出来，可能没下载完。' % file.name) from None
    match = re.fullmatch(r'models--(.+)', folder.parent.parent.name) if folder.parent.name == 'snapshots' else None
    name = (match.group(1) if match else folder.name).replace('--', '/')
    return {'path': str(folder.resolve() if not match else folder), 'name': name, 'parameters': parameters, 'half': half,
            'bytes': sum(p.stat().st_size for p in files)}


def installed(root):
    """Usable models already on this computer."""
    home = os.environ.get('HF_HOME') or os.path.join(os.environ.get('XDG_CACHE_HOME') or Path.home() / '.cache', 'huggingface')
    cache = Path(os.environ.get('HF_HUB_CACHE') or os.path.join(home, 'hub'))
    found, seen = [], set()
    for folder in [*sorted(cache.glob('models--*/snapshots/*')), *sorted((Path(root) / 'originals').glob('*'))]:
        try:
            info = folder_info(folder)
        except (ValueError, OSError):
            continue
        if folder.parent.name == 'originals':
            info['name'] = folder.name.replace('--', '/')
        if info['name'] not in seen:
            seen.add(info['name'])
            found.append(info)
    return found


def choose_folder(title):
    """Path from the system's folder dialog, '' when cancelled, None when there is no dialog."""
    if sys.platform == 'win32':
        script = ("Add-Type -AssemblyName System.Windows.Forms;[Console]::OutputEncoding=[Text.Encoding]::UTF8;$o=New-Object Windows.Forms.Form -Property @{TopMost=$true};"
                  "$d=New-Object Windows.Forms.FolderBrowserDialog;$d.Description=$env:CC_TITLE;if($d.ShowDialog($o) -eq 'OK'){$d.SelectedPath}")
        command = ['powershell', '-NoProfile', '-STA', '-Command', script]
    elif sys.platform == 'darwin':
        command = ['osascript', '-e', 'on run argv', '-e', 'activate', '-e', 'POSIX path of (choose folder with prompt (item 1 of argv))', '-e', 'end run', title]
    elif shutil.which('zenity') and (os.environ.get('DISPLAY') or os.environ.get('WAYLAND_DISPLAY')):
        command = ['zenity', '--file-selection', '--directory', '--title', title]
    elif shutil.which('kdialog') and (os.environ.get('DISPLAY') or os.environ.get('WAYLAND_DISPLAY')):
        command = ['kdialog', '--title', title, '--getexistingdirectory', str(Path.home())]
    else:
        return None
    try:
        done = subprocess.run(command, capture_output=True, timeout=600, env=dict(clean_environment(), CC_TITLE=title), **QUIET)
    except (OSError, subprocess.SubprocessError):
        return None
    return done.stdout.decode('utf-8', 'replace').strip()


# ---- Running a job ----
class Stopped(Exception):
    """The user stopped the job while it was being set up."""


def process_alive(pid):
    if sys.platform == 'win32':
        kernel = ctypes.windll.kernel32
        kernel.OpenProcess.restype = ctypes.c_void_p
        handle = kernel.OpenProcess(0x1000, False, pid)
        if not handle:
            return False
        code = ctypes.c_ulong()
        kernel.GetExitCodeProcess(ctypes.c_void_p(handle), ctypes.byref(code))
        kernel.CloseHandle(ctypes.c_void_p(handle))
        return code.value == 259
    try:
        os.kill(pid, 0)
        return True
    except ProcessLookupError:
        return False
    except PermissionError:
        return True


def end_process(pid, process=None):
    """End a job and the programs it started. A job of this app has a `process` to collect."""
    if sys.platform == 'win32':
        subprocess.run(['taskkill', '/PID', str(pid), '/T', '/F'], capture_output=True, **QUIET)
        return
    for sent in (signal.SIGTERM, signal.SIGKILL):
        try:
            os.killpg(pid, sent)
        except ProcessLookupError:
            return
        deadline = time.time() + 10
        while (process.poll() is None if process else process_alive(pid)) and time.time() < deadline:
            time.sleep(.1)


class LocalRunner:
    def __init__(self, root, stop=None, models=None):
        self.root = Path(root)
        self.stop = stop or threading.Event()
        self.models = models or (lambda: self.root / 'models')
        self.process = None

    # ---- Tools ----
    @property
    def python(self):
        return self.root / 'env' / ('Scripts/python.exe' if sys.platform == 'win32' else 'bin/python')

    @property
    def ready(self):
        return self._stamp() == ENVIRONMENT_VERSION and self.python.exists()

    def _stamp(self):
        try:
            return (self.root / 'env' / 'cc-ready').read_text()
        except OSError:
            return ''

    def _uv(self, notify):
        import requests
        name = 'uv.exe' if sys.platform == 'win32' else 'uv'
        path = self.root / 'tools' / name
        if path.exists():
            return path
        notify({'message': '正在下载安装工具'})
        path.parent.mkdir(parents=True, exist_ok=True)
        file = UV_FILES[machine()]
        archive = path.parent / file
        with requests.get(UV + file, stream=True, timeout=(15, 60)) as response:
            response.raise_for_status()
            with open(archive, 'wb') as out:
                for chunk in response.iter_content(1024 * 1024):
                    if self.stop.is_set():
                        raise Stopped
                    out.write(chunk)
        partial = path.with_suffix('.partial')
        if file.endswith('.zip'):
            with zipfile.ZipFile(archive) as bundle:
                partial.write_bytes(bundle.read(next(n for n in bundle.namelist() if n.split('/')[-1] == name)))
        else:
            with tarfile.open(archive) as bundle:
                partial.write_bytes(bundle.extractfile(next(m for m in bundle.getmembers() if m.name.split('/')[-1] == name)).read())
        partial.chmod(0o755)
        partial.replace(path)
        archive.unlink()
        return path

    def _tool(self, command, message):
        with open(self.root / 'install.log', 'ab') as log:
            process = subprocess.Popen([str(part) for part in command], stdout=log, stderr=subprocess.STDOUT, stdin=subprocess.DEVNULL, cwd=self.root,
                                       env=dict(clean_environment(), UV_CACHE_DIR=str(self.root / 'cache'), UV_PYTHON_INSTALL_DIR=str(self.root / 'python')),
                                       **(QUIET or {'start_new_session': True}))
        while process.poll() is None:
            if self.stop.wait(.5):
                end_process(process.pid, process)
                process.wait(20)
                raise Stopped
        if process.returncode:
            raise RuntimeError('%s，请检查网络后重试。详细记录在 %s' % (message, self.root / 'install.log'))

    def install(self, notify):
        """A separate Python with PyTorch for this computer; once, 1 to 3 GB."""
        if self.ready:
            return
        if machine() not in UV_FILES:
            raise ValueError('这台电脑的系统不支持在本机运行，请改用 Kaggle。')
        if shutil.disk_usage(self.root).free < 12e9:
            raise ValueError('磁盘空间不够，安装运行环境需要约 12 GB 可用空间。')
        import requests
        try:
            uv = self._uv(notify)
        except requests.RequestException:
            raise RuntimeError('连不上 GitHub，无法下载安装工具，请检查网络后重试。') from None
        notify({'message': '正在安装运行环境（只需一次，约 1–3 GB，几分钟到十几分钟）'})
        self._tool([uv, 'venv', '--clear', '--python', '3.12', '--python-preference', 'only-managed', self.root / 'env'], '安装 Python 失败')
        packages = PACKAGES + (['bitsandbytes'] if graphics() else [])
        install, failed = [uv, 'pip', 'install', '--python', self.python], '安装 PyTorch 失败'
        try:
            self._tool([*install, '--torch-backend', 'auto', *packages], failed)
        except RuntimeError:
            # PyTorch's own server is out of reach: PyPI has the same version, except for NVIDIA cards on Windows.
            if sys.platform == 'win32' and graphics():
                raise
            notify({'message': '正在换一个下载源重试'})
            self._tool([*install, *packages], failed)
        shutil.rmtree(self.root / 'cache', ignore_errors=True)
        (self.root / 'env' / 'cc-ready').write_text(ENVIRONMENT_VERSION)

    # ---- The calls Workshop makes ----
    def _folder(self, job):
        if not re.fullmatch(r'[a-f0-9]{32}', job):
            raise ValueError('Invalid job')
        return self.root / 'jobs' / job

    def _pid(self, job):
        try:
            return int((self._folder(job) / 'pid').read_text())
        except (OSError, ValueError):
            return None

    def _alive(self, job):
        if self.process is not None and self.process.poll() is not None:
            return False
        pid = self._pid(job)
        return pid is not None and process_alive(pid)

    def workshop_start(self, job, config, rows, progress):
        self.root.mkdir(parents=True, exist_ok=True)
        self.install(progress)
        if self.stop.is_set():
            raise Stopped
        for name in ('jobs', 'source'):
            shutil.rmtree(self.root / name, ignore_errors=True)
        folder = self._folder(job)
        folder.mkdir(parents=True)
        here = hardware()
        models = self.models()
        config = dict(config, memory=here['memory'], models=str(models))
        (folder / 'config.json').write_text(json.dumps(config, ensure_ascii=False), encoding='utf-8')
        program = self.root / 'remote_workshop.py'
        program.write_text(Path(__file__).with_name('remote_workshop.py').read_text(encoding='utf-8'), encoding='utf-8')
        env = clean_environment()
        env.update(CC_WORKSHOP_ROOT=str(self.root), HF_HUB_DISABLE_PROGRESS_BARS='1', HF_HUB_DISABLE_TELEMETRY='1', HF_HUB_DISABLE_XET='1', TOKENIZERS_PARALLELISM='false',
                   PYTORCH_ENABLE_MPS_FALLBACK='1', PYTHONUNBUFFERED='1', PYTHONUTF8='1')
        # Its own process group: a restarted app finds the job still running.
        group = {'creationflags': QUIET['creationflags'] | subprocess.CREATE_NEW_PROCESS_GROUP} if QUIET else {'start_new_session': True}
        with open(folder / 'log.txt', 'ab') as log:
            self.process = subprocess.Popen([str(self.python), str(program), str(folder)], stdout=log, stderr=subprocess.STDOUT, stdin=subprocess.DEVNULL, env=env, cwd=folder, **group)
        (folder / 'pid').write_text(str(self.process.pid))

    def workshop_call(self, function, job, *args):
        folder = self._folder(job)
        if function == 'poll':
            if not folder.is_dir():
                raise ValueError('这个任务的文件已经不在了。')
            alive = self._alive(job)
            return dict(read_events(str(folder / 'events.jsonl'), *args), alive=alive)
        if function == 'finish':
            (folder / 'finish').touch()
        elif function == 'stop':
            if self._alive(job):
                end_process(self._pid(job), self.process)
                if self.process is not None:
                    self.process.wait(20)
            self.clean()
        else:
            raise ValueError('Unknown call')

    def clean(self):
        """Half-finished files; never the originals."""
        shutil.rmtree(self.root / 'source', ignore_errors=True)
        (self.root / 'middle.gguf').unlink(missing_ok=True)
