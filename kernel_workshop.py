"""Workshop calls inside the Kaggle notebook kernel. Each returns quickly, except
save and fetch, which move a finished model to and from the user's private storage."""
import base64
import gzip
import json
import os
import re
import shutil
import signal
import subprocess
import sys
import tempfile
import time

ROOT = '/kaggle/temp/cc-workshop'
MODELS = ROOT + '/models'
DOWNLOAD = '/kaggle/working/cc-download.bin'
MARK = 'cc-media-studio-workshop'


def _folder(job):
    if not re.fullmatch(r'[a-f0-9]{32}', job):
        raise ValueError('Invalid job')
    return os.path.join(ROOT, 'jobs', job)


def _file(slug):
    if not re.fullmatch(r'[a-z0-9-]{1,40}', slug):
        raise ValueError('Invalid model')
    return os.path.join(MODELS, slug + '.gguf')


def _progress(phase, message, percent=None):
    print('COMFY_PROGRESS:' + json.dumps({'phase': phase, 'message': message, 'percent': percent}), flush=True)


def begin(job):
    """An empty folder for the job, with the GPUs and disk freed for it."""
    others = os.path.join(ROOT, 'jobs')
    if any(_alive(os.path.join(others, name)) for name in (os.listdir(others) if os.path.isdir(others) else ())):
        raise ValueError('这个 Kaggle 会话里已有一个工坊任务在运行，可能是在另一台设备上开始的。请等它完成，或在设置里释放会话。')
    chat = sys.modules['__main__'].__dict__.get('_CC_LLM')
    if chat is not None:
        chat.stop()
    # Weights of image, video and chat models can be downloaded again; the job needs the disk.
    for path in ('/kaggle/temp/cc-media-models', '/kaggle/temp/cc-media-video', '/kaggle/temp/qwen-image-assets',
                 '/kaggle/temp/cc-llm/models', ROOT + '/source', ROOT + '/jobs'):
        shutil.rmtree(path, ignore_errors=True)
    os.makedirs(_folder(job))


def add_data(job, part):
    with open(os.path.join(_folder(job), 'data.b64'), 'a') as handle:
        handle.write(part)


def launch(job, config):
    folder = _folder(job)
    packed = os.path.join(folder, 'data.b64')
    if os.path.exists(packed):
        with open(packed) as source, open(os.path.join(folder, 'data.jsonl'), 'wb') as out:
            out.write(gzip.decompress(base64.b64decode(source.read())))
        os.remove(packed)
    with open(os.path.join(folder, 'config.json'), 'w', encoding='utf-8') as handle:
        json.dump(config, handle, ensure_ascii=False)
    env = {k: v for k, v in os.environ.items() if not k.startswith('KAGGLE_')}
    env.update(HF_HUB_DISABLE_PROGRESS_BARS='1', TOKENIZERS_PARALLELISM='false', PYTORCH_CUDA_ALLOC_CONF='expandable_segments:True', PYTHONUNBUFFERED='1')
    with open(os.path.join(folder, 'log.txt'), 'ab') as log:
        # Its own process group: it outlives this kernel, and stop() reaches its children.
        process = subprocess.Popen([sys.executable, os.path.join(ROOT, 'remote_workshop.py'), folder], stdout=log, stderr=subprocess.STDOUT,
                                   stdin=subprocess.DEVNULL, env=env, cwd=folder, start_new_session=True)
    with open(os.path.join(folder, 'pid'), 'w') as handle:
        handle.write(str(process.pid))
    return process.pid


def _alive(folder):
    try:
        with open(os.path.join(folder, 'pid')) as handle:
            pid = int(handle.read())
        with open('/proc/%d/stat' % pid) as handle:
            # The state follows the name in brackets; Z is finished but not collected.
            return pid if handle.read().rsplit(')', 1)[1].split()[0] != 'Z' else None
    except (OSError, ValueError, IndexError):
        return None


def read_events(path, offset, limit):
    """New events after `offset`: whole lines only."""
    raw = b''
    if os.path.exists(path):
        with open(path, 'rb') as handle:
            handle.seek(offset)
            raw = handle.read(limit)
    raw = raw[:raw.rfind(b'\n') + 1]
    return {'events': [json.loads(line) for line in raw.splitlines()], 'offset': offset + len(raw), 'more': len(raw) > limit // 2}


def poll(job, offset, limit):
    folder = _folder(job)
    if not os.path.isdir(folder):
        raise ValueError('这个会话里没有该任务。')
    # Asked first: events written by a job that ends right now are then still read.
    alive = _alive(folder) is not None
    return dict(read_events(os.path.join(folder, 'events.jsonl'), offset, limit), alive=alive)


def finish(job):
    open(os.path.join(_folder(job), 'finish'), 'w').close()


def stop(job):
    folder = _folder(job)
    pid = _alive(folder)
    if pid:
        for sent in (signal.SIGTERM, signal.SIGKILL):
            try:
                os.killpg(pid, sent)
            except ProcessLookupError:
                break
            deadline = time.time() + 10
            while _alive(folder) and time.time() < deadline:
                time.sleep(.2)
    for path in (ROOT + '/source', ROOT + '/middle.gguf'):
        shutil.rmtree(path, ignore_errors=True) if os.path.isdir(path) else os.path.exists(path) and os.remove(path)


def expose(slug, offset, size):
    """Copy a piece of a model to where the notebook server can hand it out."""
    with open(_file(slug), 'rb') as source, open(DOWNLOAD, 'wb') as out:
        source.seek(offset)
        out.write(source.read(size))
    return os.path.basename(DOWNLOAD)


def unexpose():
    if os.path.exists(DOWNLOAD):
        os.remove(DOWNLOAD)


def _account(handle, token):
    values = {'KAGGLE_USERNAME': handle.split('/')[0], 'KAGGLE_API_TOKEN': None, 'KAGGLE_KEY': None}
    values['KAGGLE_API_TOKEN' if token.startswith('KGAT_') else 'KAGGLE_KEY'] = token
    return values


def _http(handle, token):
    import requests
    http = requests.Session()
    if token.startswith('KGAT_'):
        http.headers['Authorization'] = 'Bearer ' + token
    else:
        http.auth = (handle.split('/')[0], token)
    return http


def _dataset(handle, token):
    """The private dataset's details, or None. Kaggle answers 403 for a missing private one."""
    with _http(handle, token) as http:
        response = http.get('https://www.kaggle.com/api/v1/datasets/view/' + handle, timeout=(20, 60))
    if response.status_code in (403, 404):
        return None
    if response.status_code == 401:
        raise ValueError('Kaggle 拒绝了这个 Key，请在账号设置里更新。')
    response.raise_for_status()
    return response.json()


def save(slug, handle, token):
    """Upload a finished model as a new private dataset of the user."""
    path = _file(slug)
    if not os.path.exists(path):
        raise ValueError('这个模型已随会话释放，无法再保存。')
    _progress('save', '正在上传到你的 Kaggle 私有数据集')
    from kagglehub import datasets
    api = datasets.dataset_upload.__globals__
    # The public helper adds a version to an existing dataset; this one only creates.
    create = datasets.create_dataset_or_version.__globals__['_create_dataset']
    values = _account(handle, token)
    old = {name: os.environ.get(name) for name in values}

    def apply(settings):
        for name, value in settings.items():
            os.environ.pop(name, None) if value is None else os.environ.__setitem__(name, value)
    with tempfile.TemporaryDirectory(dir=ROOT) as bundle:
        os.link(path, os.path.join(bundle, 'model.gguf'))
        with open(path[:-5] + '.json') as source:
            info = dict(json.load(source), made_by=MARK)
        with open(os.path.join(bundle, 'model.json'), 'w') as out:
            json.dump(info, out)
        try:
            apply(values)
            uploads = api['upload_files_and_directories'](bundle, item_type=api['ApiBlobType'].DATASET,
                                                          ignore_patterns=api['normalize_patterns'](default=api['DEFAULT_IGNORE_PATTERNS'], additional=None))
            create(api['parse_dataset_handle'](handle), uploads)
        except Exception as error:
            print('save failed:', type(error).__name__, flush=True)
            raise ValueError('上传到 Kaggle 失败。请检查账号的 Key 和存储空间；模型仍在会话里。') from None
        finally:
            apply(old)
    _progress('save', '上传完成，Kaggle 正在处理')
    deadline = time.time() + 300
    while time.time() < deadline:
        found = _dataset(handle, token)
        if found:
            if found.get('isPrivate') is not True:
                raise ValueError('数据集不是私有的，请到 Kaggle 上检查。')
            return True
        time.sleep(5)
    raise ValueError('文件已上传，但 Kaggle 还没处理完。请稍后到 Kaggle 数据集页面确认。')


def fetch(slug, handle, token):
    """Bring a saved model back into this session. False when it is not saved either."""
    path = _file(slug)
    if os.path.exists(path):
        return True
    found = _dataset(handle, token)
    if not found:
        return False
    os.makedirs(MODELS, exist_ok=True)
    partial = path + '.partial'
    base = 'https://www.kaggle.com/api/v1/datasets/download/%s/%s?raw=true'
    with _http(handle, token) as http:
        info = http.get(base % (handle, 'model.json'), timeout=(20, 60))
        info.raise_for_status()
        info = info.json()
        if info.get('made_by') != MARK:
            return False
        done, last, tries = 0, 0, 0
        open(partial, 'wb').close()
        while done < info['bytes']:
            try:
                with http.get(base % (handle, 'model.gguf'), headers={'Range': 'bytes=%d-' % done} if done else {}, stream=True, timeout=(20, 120)) as response:
                    response.raise_for_status()
                    if done and response.status_code != 206:
                        done = 0
                    with open(partial, 'r+b') as out:
                        out.seek(done)
                        out.truncate()
                        for chunk in response.iter_content(8 * 1024 * 1024):
                            out.write(chunk)
                            done += len(chunk)
                            if time.time() - last > 2:
                                last = time.time()
                                _progress('download', '正在取回你保存的模型', round(100 * done / info['bytes'], 1))
            except Exception as error:
                tries += 1
                print('fetch interrupted:', type(error).__name__, flush=True)
            if done < info['bytes'] and tries >= 5:
                raise ValueError('取回保存的模型失败，请稍后重试。')
            if done < info['bytes']:
                time.sleep(2)
    if done != info['bytes']:
        raise ValueError('取回的模型不完整，请重试。')
    os.replace(partial, path)
    with open(path[:-5] + '.json', 'w') as out:
        json.dump(info, out)
    return True
