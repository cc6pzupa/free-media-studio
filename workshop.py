"""Model workshop, local side: checks a request, runs it on the Kaggle session
and keeps its progress. remote_workshop.py does the work over there.

Workshop           one job at a time for the local worker; survives a restart
WorkshopSession    talks to the job through the notebook kernel
parse_dataset      training examples from JSONL, JSON or CSV
"""
import base64
import csv
import gzip
import io
import json
import os
import re
import secrets
import threading
import time
from pathlib import Path

from local_workshop import LocalRunner, Stopped, folder_info
from model_search import MAX_WEIGHT_BYTES, published

ROOT = '/kaggle/temp/cc-workshop'
WORKSHOP_FILES = ('remote_workshop.py', 'kernel_workshop.py')
KINDS = ('abliterate', 'lora')
QUANTS = ('Q4_K_M', 'Q5_K_M', 'Q6_K', 'Q8_0')
LENGTHS = (512, 1024, 2048, 4096)
MAX_DATASET_BYTES = 20 * 1024 * 1024
MAX_ROWS = 50000
RUNNING = ('starting', 'running', 'stopping')
# A finished model stays in the session's memory-backed disk only: keep the session longer.
HOLD_MINUTES = 60
EVENT_BYTES = 256 * 1024
DOWNLOAD_CHUNK = 64 * 1024 * 1024


class SessionEnded(RuntimeError):
    def __init__(self):
        super().__init__('Kaggle 会话已经结束，会话里的内容没有了。')


# ---- Training data ----
ROLE_NAMES = {'human': 'user', 'user': 'user', 'gpt': 'assistant', 'assistant': 'assistant', 'bot': 'assistant', 'model': 'assistant', 'system': 'system'}
QUESTION_KEYS = ('instruction', 'prompt', 'question', 'input', 'query', '问题', '提问', '指令')
ANSWER_KEYS = ('output', 'response', 'answer', 'completion', 'chosen', '回答', '答案', '输出')


def _conversation(row):
    """One example as chat messages, or None when it has no question or no answer."""
    if isinstance(row, list):
        row = {'messages': row}
    if not isinstance(row, dict):
        return None
    turns = row.get('messages') or row.get('conversations') or row.get('conversation')
    if isinstance(turns, list):
        messages = []
        for turn in turns:
            if not isinstance(turn, dict):
                return None
            role = ROLE_NAMES.get(str(turn.get('role') or turn.get('from') or '').lower())
            content = turn.get('content') if turn.get('content') is not None else turn.get('value')
            if role is None or not isinstance(content, str):
                return None
            if content.strip():
                messages.append({'role': role, 'content': content})
    else:
        row = {str(key).strip().lower(): value for key, value in row.items() if key is not None}
        text = lambda key: str(row[key]).strip() if row.get(key) is not None else ''
        key = next((k for k in QUESTION_KEYS if text(k)), None)
        answer = next((text(k) for k in ANSWER_KEYS if text(k)), '')
        if not key or not answer:
            return None
        question = text(key)
        if key != 'input' and text('input'):
            question += '\n\n' + text('input')
        messages = [{'role': 'user', 'content': question}, {'role': 'assistant', 'content': answer}]
        if text('system'):
            messages.insert(0, {'role': 'system', 'content': text('system')})
    roles = [m['role'] for m in messages]
    if roles and roles[0] == 'system':
        roles = roles[1:]
    # Chat templates require question and answer in turn, starting with a question.
    if len(roles) < 2 or any(role != ('user', 'assistant')[i % 2] for i, role in enumerate(roles)):
        return None
    if roles[-1] == 'user':
        messages.pop()
    return {'messages': messages}


def parse_dataset(text):
    """(examples, number of unusable rows) from JSONL, a JSON array, or CSV/TSV with a header."""
    if not isinstance(text, str) or not text.strip():
        raise ValueError('训练数据为空。')
    if len(text.encode('utf-8')) > MAX_DATASET_BYTES:
        raise ValueError('训练数据不能超过 20 MB。')
    text = text.lstrip('\ufeff').strip()
    rows, bad = [], 0
    if text[0] == '[':
        try:
            rows = json.loads(text)
        except ValueError:
            raise ValueError('JSON 格式有误，请检查括号、引号和逗号。') from None
    elif text[0] == '{':
        for line in text.splitlines():
            if not line.strip():
                continue
            try:
                rows.append(json.loads(line))
            except ValueError:
                bad += 1
        if not rows:
            try:
                whole = json.loads(text)
            except ValueError:
                raise ValueError('JSON 格式有误，请检查括号、引号和逗号。') from None
            # {"data": [...]} and similar wrappers
            rows, bad = next((v for v in whole.values() if isinstance(v, list)), [whole]), 0
    else:
        header = text.splitlines()[0]
        delimiter = '\t' if '\t' in header else ','
        csv.field_size_limit(MAX_DATASET_BYTES)
        try:
            rows = list(csv.DictReader(io.StringIO(text), delimiter=delimiter))
        except csv.Error:
            raise ValueError('CSV 格式有误。') from None
        names = {str(name).strip().lower() for name in (rows[0] if rows else {}) if name}
        if not names & set(QUESTION_KEYS) or not names & set(ANSWER_KEYS):
            raise ValueError('看不懂这份数据。请用 JSONL / JSON，或表头为 问题,回答（或 prompt,response）的 CSV。')
    if len(rows) > MAX_ROWS:
        raise ValueError('最多 %d 条数据。' % MAX_ROWS)
    clean = [_conversation(row) for row in rows]
    good = [row for row in clean if row]
    if not good:
        raise ValueError('没有找到可用的问答。每条需要有问题和回答，例如 {"prompt":"…","response":"…"}。')
    return good, bad + len(clean) - len(good)


def dataset_summary(text):
    rows, bad = parse_dataset(text)
    preview = [{'question': next(m['content'] for m in row['messages'] if m['role'] == 'user')[:300],
                'answer': next(m['content'] for m in row['messages'] if m['role'] == 'assistant')[:300]} for row in rows[:3]]
    return {'count': len(rows), 'skipped': bad, 'characters': sum(len(m['content']) for row in rows for m in row['messages']), 'preview': preview}


# ---- Settings ----
def _number(body, key, default, low, high, integer=False):
    value = body.get(key, default)
    if isinstance(value, bool) or not isinstance(value, (int, float)) or not low <= value <= high:
        raise ValueError('%s 需在 %s 到 %s 之间。' % (key, low, high))
    if integer and value != int(value):
        raise ValueError('%s 需为整数。' % key)
    return int(value) if integer else float(value)


def _lines(body, key):
    value = body.get(key) or []
    if not isinstance(value, list) or not all(isinstance(line, str) for line in value):
        raise ValueError('提示词需为文字列表。')
    lines = [line.strip() for line in value if line.strip()]
    if len(lines) > 500 or any(len(line) > 1000 for line in lines):
        raise ValueError('自定义提示词最多 500 条，每条不超过 1000 字。')
    return lines


def validate(body):
    """(configuration for the Kaggle side, training rows or None)"""
    from llm_session import validate_name
    if not isinstance(body, dict) or body.get('kind') not in KINDS:
        raise ValueError('请选择破甲或微调。')
    where = body.get('where', 'kaggle')
    if where not in ('kaggle', 'local'):
        raise ValueError('运行位置无效。')
    if where == 'local' and body['kind'] != 'abliterate':
        raise ValueError('在这台电脑上目前只能破甲，微调请用 Kaggle。')
    folder = None
    if body.get('path'):
        folder = folder_info(body['path'])
        model = folder['name']
        if where == 'kaggle' and folder['bytes'] > MAX_WEIGHT_BYTES:
            raise ValueError('这个模型有 %.0f GB，Kaggle 会话的磁盘最多处理 33 GB（约 14–16B）。' % (folder['bytes'] / 1e9))
    else:
        model = validate_name(body.get('model'))
    if not folder and ':' in model or model.startswith('workshop/'):
        raise ValueError('请填写原版模型的名称，例如 Qwen/Qwen3-8B。')
    if not folder and model.lower().endswith('gguf'):
        raise ValueError('GGUF 版不能修改，请填写原版模型，例如 Qwen/Qwen3-8B。')
    quant = body.get('quant', 'Q4_K_M')
    if quant not in QUANTS:
        raise ValueError('输出精度无效。')
    kind = body['kind']
    config = {'kind': kind, 'model': model, 'quant': quant, 'where': where}
    if folder:
        config.update(path=folder['path'], half=folder['half'], folder=True)
    suffix = '-abliterated' if kind == 'abliterate' else '-lora'
    name = body.get('name') or model.split('/')[-1] + suffix
    if not isinstance(name, str):
        raise ValueError('名称无效。')
    slug = re.sub(r'[^a-z0-9]+', '-', name.lower()).strip('-')
    if not slug:
        raise ValueError('名称请用字母或数字。')
    config['slug'] = slug[:32].strip('-') if body.get('name') or len(slug) <= 32 else (slug[:32 - len(suffix)].strip('-') + suffix)
    if kind == 'abliterate':
        if body.get('mode', 'search') not in ('search', 'all'):
            raise ValueError('破甲方式无效。')
        config.update(mode=body.get('mode', 'search'), strength=_number(body, 'strength', 1.0, .3, 1.5),
                      test_math=body.get('test_math', True) is True, extra_refused=_lines(body, 'extra_refused'), extra_normal=_lines(body, 'extra_normal'))
        # An uneven pair would measure the difference in topic or language instead of refusal.
        if bool(config['extra_refused']) != bool(config['extra_normal']):
            raise ValueError('自定义提示词需要两组都填：会拒答的问题和普通问题。')
        return config, None
    config.update(epochs=_number(body, 'epochs', 3, 1, 20, True), rank=_number(body, 'rank', 16, 4, 64, True),
                  rate=_number(body, 'rate', 2e-4, 1e-6, 1e-2), batch=_number(body, 'batch', 4, 1, 32, True),
                  max_length=_number(body, 'max_length', 1024, 128, 8192, True), test_questions=_lines(body, 'test_questions')[:4])
    if config['max_length'] not in LENGTHS:
        raise ValueError('最大长度需为 %s 之一。' % '、'.join(map(str, LENGTHS)))
    rows, _ = parse_dataset(body.get('data'))
    if len(rows) < 2:
        raise ValueError('至少需要 2 条数据，建议 50 条以上。')
    return config, rows


# ---- Kaggle side ----
def bootstrap_code():
    """Free the image, video and chat models, then install the workshop program."""
    from llm_session import llm_bootstrap_code
    sources = {name: Path(__file__).with_name(name).read_text(encoding='utf-8') for name in WORKSHOP_FILES}
    return llm_bootstrap_code() + f'''
import os
Path({ROOT!r}).mkdir(parents=True,exist_ok=True)
for _name,_source in {sources!r}.items():(Path({ROOT!r})/_name).write_text(_source,encoding='utf-8')
if {ROOT!r} not in sys.path:sys.path.insert(0,{ROOT!r})
sys.modules.pop('kernel_workshop',None)
import kernel_workshop
'''


class WorkshopSession:
    """Short calls to the kernel; the job itself runs beside it."""
    def __init__(self, url, transport_factory=None):
        from session_runtime import JupyterTransport, ModelSession
        self.listener = None
        self.buffer = ''
        self.session = ModelSession(transport_factory or (lambda: JupyterTransport(url, output_callback=self._output)),
                                    bootstrap_code(), lifetime_seconds=None)

    def _output(self, text):
        if not self.listener:
            return
        self.buffer += text
        lines = self.buffer.split('\n')
        self.buffer = lines.pop()
        for line in lines:
            if line.startswith('COMFY_PROGRESS:'):
                try:
                    self.listener(json.loads(line.split(':', 1)[1]))
                except ValueError:
                    pass

    def call(self, function, *args, timeout=300, progress=None):
        code = ('import json,kernel_workshop\n'
                'try:_cc_answer={"ok":kernel_workshop.%s(*json.loads(%r))}\n'
                'except ValueError as _cc_error:_cc_answer={"error":str(_cc_error)}\n'
                'print("CC_WORKSHOP:"+json.dumps(_cc_answer),flush=True)\n') % (function, json.dumps(args))
        self.listener, self.buffer = progress, ''
        try:
            output = self.session.execute(code, timeout=timeout)
        finally:
            self.listener = None
        for line in output.splitlines():
            if line.startswith('CC_WORKSHOP:'):
                answer = json.loads(line.split(':', 1)[1])
                if 'error' in answer:
                    raise ValueError(answer['error'])
                return answer['ok']
        raise RuntimeError('Kaggle 会话没有返回结果。')

    def start(self, job, config, rows):
        self.call('begin', job)
        if rows:
            packed = base64.b64encode(gzip.compress('\n'.join(json.dumps(row, ensure_ascii=False) for row in rows).encode('utf-8'))).decode('ascii')
            # Jupyter refuses messages above 10 MB.
            for start in range(0, len(packed), 4 * 1024 * 1024):
                self.call('add_data', job, packed[start:start + 4 * 1024 * 1024])
        return self.call('launch', job, config)

    def close(self):
        self.session.close()


# ---- Local job ----
def fold(state, event):
    """Apply one event of the job to its saved state."""
    kind = event.get('type')
    if kind == 'progress':
        if event.get('phase') != state.get('phase'):
            state.setdefault('phases', []).append(event.get('phase'))
        state.update(phase=event.get('phase'), message=event.get('message'), percent=event.get('percent'))
    elif kind in ('signal', 'loss', 'check', 'layer', 'candidate'):
        value = {k: v for k, v in event.items() if k not in ('type', 't')}
        if kind == 'signal':
            state['signal'] = value.get('values')
        else:
            state.setdefault({'loss': 'losses', 'check': 'checks', 'layer': 'layers', 'candidate': 'candidates'}[kind], []).append(value)
    elif kind == 'best':
        state['best'] = event.get('layer')
    elif kind == 'baseline':
        state['baseline'] = event.get('refusal')
    elif kind in ('model', 'dataset', 'score', 'device'):
        state[kind] = {k: v for k, v in event.items() if k not in ('type', 't')}
    elif kind == 'done':
        state.update(state='complete', result=event.get('result'), phase='complete', message='模型已做好，保存在 %s' % event['result']['file'] if (event.get('result') or {}).get('file') else '模型已做好，可以直接聊天。', percent=100, finished=time.time())
    elif kind == 'error':
        state.update(state='error', message=event.get('message') or '运行出错。', percent=None, finished=time.time())
    return state


def thin(points, limit=400):
    """At most `limit` points for the chart: averages of neighbours keep the shape."""
    if len(points) <= limit:
        return points
    size = len(points) / limit
    result = []
    for i in range(limit):
        group = points[int(i * size):int((i + 1) * size)]
        result.append({'step': group[-1]['step'], 'loss': round(sum(p['loss'] for p in group) / len(group), 4)})
    return result


class Workshop:
    """The one workshop job of the local worker. `core` supplies the account's session."""
    def __init__(self, core, directory, interval=3):
        self.core = core
        self.path = Path(directory) / 'workshop.json'
        self.interval = interval
        self.lock = threading.RLock()
        self.thread = None
        self.stop_requested = threading.Event()
        self.state = None
        self.models = []
        self.sources = []  # original models uploaded from this computer
        self.task = None  # saving or downloading a finished model
        self.local = LocalRunner(Path(directory) / 'workshop', self.stop_requested, lambda: download_folder(self.path.parent))
        try:
            saved = json.loads(self.path.read_text(encoding='utf-8'))
            self.state, self.models, self.sources = saved.get('job'), saved.get('models') or [], saved.get('sources') or []
        except (OSError, ValueError, AttributeError):
            pass

    def _save(self):
        temporary = self.path.with_suffix('.tmp')
        self.path.parent.mkdir(parents=True, exist_ok=True, mode=0o700)
        fd = os.open(temporary, os.O_CREAT | os.O_TRUNC | os.O_WRONLY, 0o600)
        with os.fdopen(fd, 'w', encoding='utf-8') as handle:
            json.dump({'job': self.state, 'models': self.models, 'sources': self.sources}, handle, ensure_ascii=False)
        temporary.replace(self.path)

    @property
    def on_computer(self):
        return bool(self.state and self.state.get('where') == 'local')

    @property
    def uploading(self):
        """A model is on its way to Kaggle: a session that runs meanwhile would only cost quota."""
        return bool(self.busy and self.state['state'] == 'starting' and self.state.get('phase') == 'upload')

    @property
    def on_session(self):
        """The Kaggle session belongs to the workshop now."""
        return self.busy and not (self.on_computer and self.state['state'] in RUNNING)

    @property
    def busy(self):
        return bool(self.state and self.state['state'] in RUNNING and self.thread and self.thread.is_alive()) or bool(self.task and self.task['state'] == 'running')

    def holding(self, account):
        """A finished model exists only in the session: do not release it too early."""
        return any(m['account'] == account and m.get('session') and not m.get('saved') and not m.get('file') for m in self.models)

    def session_gone(self, account=None):
        with self.lock:
            changed = [m for m in self.models if m.get('session') and m['account'] in (account or self.core.config['user'],)]
            for model in changed:
                model['session'] = False
            if changed:
                self._save()

    def status(self):
        with self.lock:
            job = dict(self.state) if self.state else None
            if job:
                job['losses'] = thin(job.get('losses') or [])
                job.pop('offset', None)
                if job['state'] in RUNNING and not self.busy:
                    job['message'] = '等待连接账号 %s 后继续显示进度' % job['account'] if job['account'] else '正在恢复'
            return {'job': job, 'models': [dict(m) for m in self.models], 'sources': [dict(s) for s in self.sources], 'local_ready': self.local.ready, 'task': dict(self.task) if self.task else None}

    def start(self, body, account=None):
        config, rows = validate(body)
        local = config['where'] == 'local'
        with self.lock:
            if self.busy:
                raise ValueError('模型工坊正在运行，请等它完成或先停止。')
            taken = {m['slug'] for m in self.models}
            base, n = config['slug'], 2
            while config['slug'] in taken:
                config['slug'] = base[:29].strip('-') + '-%d' % n
                n += 1
            config['started'] = time.time()
            self.state = {'id': secrets.token_hex(16), 'where': config['where'], 'account': None if local else account, 'state': 'starting', 'phase': 'upload' if config.get('path') and not local else 'session',
                          'message': '正在准备运行环境' if local else '正在检查模型' if config.get('path') else '正在准备 Kaggle 会话', 'percent': None,
                          'started': config['started'], 'offset': 0, 'rows': len(rows) if rows else None,
                          'config': {k: v for k, v in config.items() if k not in ('extra_refused', 'extra_normal', 'started', 'path', 'half')}}
            self._save()
            self._launch(config, rows)
            return self.status()

    def resume(self, account=None):
        """After a restart: pick up the job that kept running on Kaggle or, without an account, here."""
        with self.lock:
            if not self.state or self.state['state'] not in RUNNING or self.thread and self.thread.is_alive() or self.state.get('account') != account:
                return
            if self.state['state'] == 'starting':
                self.state.update(state='error', message='上传时应用被关闭。重新开始会接着传，已传的部分不会丢。' if self.state.get('phase') == 'upload' else '启动时应用被关闭，请重新开始。', finished=time.time())
                self._save()
                return
            self._launch(None, None)

    def _launch(self, config, rows):
        self.stop_requested.clear()
        if self.state['state'] == 'stopping':
            self.stop_requested.set()
        self.thread = threading.Thread(target=self._run, args=(config, rows), daemon=True)
        self.thread.start()

    def stop(self, finish=False):
        with self.lock:
            if not self.state or self.state['state'] not in RUNNING:
                raise ValueError('没有正在运行的任务。')
            if not self.busy:
                self._fail('已停止跟踪这个任务。', 'cancelled')
                return self.status()
            if finish:
                if self.state.get('phase') != 'train':
                    raise ValueError('训练开始后才能提前结束。')
                self.state['finishing'] = True
            else:
                self.state.update(state='stopping', message='正在停止')
                self.stop_requested.set()
            self._save()
        return self.status()

    def _fail(self, message, state='error'):
        with self.lock:
            self.state.update(state=state, message=message, percent=None, finished=time.time())
            self._save()

    def _notify(self, event):
        with self.lock:
            if self.state['state'] == 'starting':
                fold(self.state, {'type': 'progress', 'phase': 'upload' if event.get('phase') == 'upload' else 'session', 'message': event.get('message'), 'percent': event.get('percent')})

    def _run(self, config, rows):
        local, job = self.on_computer, self.state['id']
        backend = self.local if local else self.core.backend
        try:
            if config is not None:
                if config.get('path') and not local:
                    config = self._bring(backend, config)
                    if self.stop_requested.is_set():
                        raise Stopped
                backend.workshop_start(job, config, rows, self._notify)
                with self.lock:
                    if self.state['state'] == 'starting':
                        self.state['state'] = 'running'
                    self._save()
            self._follow(backend, job)
        except Stopped:
            self._fail('已停止。', 'cancelled')
        except ValueError as error:
            self._fail(str(error))
        except Exception as error:
            text = str(error)
            self._fail(text if isinstance(error, (RuntimeError, TimeoutError)) and text and 'http' not in text.lower()
                       else '无法在这台电脑上启动，请重试。' if local else '无法在 Kaggle 上启动，请检查网络后重试。')
        finally:
            if not local:
                self.core.workshop_ended()

    def _bring(self, backend, config):
        """The configuration for a model of this computer: found on Hugging Face, or uploaded."""
        from kaggle_upload import model_files
        path = config['path']
        config = {k: v for k, v in config.items() if k != 'path'}
        files = model_files(path)
        total, read = sum(p.stat().st_size for p in files), [0]

        def step(count):
            if self.stop_requested.is_set():
                raise Stopped
            read[0] += count
            self._notify({'phase': 'upload', 'message': '正在核对是不是 Hugging Face 上的原版', 'percent': min(99, round(100 * read[0] / total, 1))})
        self._notify({'phase': 'upload', 'message': '正在核对是不是 Hugging Face 上的原版', 'percent': None})
        repo = published(path, config['model'], files, step)
        if repo:
            with self.lock:
                self.state['config']['same'] = repo
                self._save()
            return dict({k: v for k, v in config.items() if k != 'folder'}, model=repo)
        slug, sent = backend.workshop_upload(path, config['model'], self.path.with_name('uploads.json'), self.stop_requested, self._notify)
        with self.lock:
            account = self.state['account']
            self.sources = [s for s in self.sources if (s['slug'], s['account']) != (slug, account)]
            self.sources.insert(0, {'slug': slug, 'name': config['model'], 'bytes': sum(size for _, size in sent), 'account': account, 'created': time.time()})
            self._save()
        return dict(config, files=backend.workshop_links(slug, sent, self.stop_requested))

    def _follow(self, backend, job):
        failures, finishing = 0, False
        while not self.core.stopping.is_set():
            try:
                if self.stop_requested.is_set():
                    backend.workshop_call('stop', job)
                    return self._fail('已停止。', 'cancelled')
                if self.state.get('finishing') and not finishing:
                    backend.workshop_call('finish', job)
                    finishing = True
                answer = backend.workshop_call('poll', job, self.state['offset'], EVENT_BYTES)
                failures = 0
            except SessionEnded as error:
                self.session_gone()
                return self._fail(str(error))
            except Exception as error:
                if type(error) is ValueError:  # an answer from the kernel, not a connection problem
                    return self._fail(str(error))
                # The job goes on while the connection is away.
                failures += 1
                if failures >= 20:
                    return self._fail('与 Kaggle 会话的连接中断了，会话可能已被 Kaggle 收回。')
                with self.lock:
                    self.state['message'] = '连接中断，正在重新连接（任务仍在 Kaggle 上运行）'
                if self.core.stopping.wait(min(30, 3 * failures)):
                    return
                continue
            with self.lock:
                for event in answer['events']:
                    fold(self.state, event)
                self.state['offset'] = answer['offset']
                if self.state['state'] == 'complete':
                    result = self.state['result']
                    self.models.insert(0, {'slug': result['slug'], 'kind': result['kind'], 'base': result['base'], 'quant': result['quant'], 'bytes': result['bytes'],
                                           'account': self.state['account'], 'created': time.time(), 'session': not self.on_computer, 'saved': False, 'file': result.get('file')})
                self._save()
                if self.state['state'] in ('complete', 'error'):
                    return
            if not answer['alive'] and not answer['events']:
                return self._fail('任务意外结束了，可能是内存不足。请关掉其他程序，或换小一点的模型重试。' if self.on_computer else '任务在 Kaggle 上意外结束了，可能是内存不足。请换小一点的模型重试。')
            if not answer['events']:
                self.stop_requested.wait(self.interval)
            elif not answer['more']:
                self.stop_requested.wait(1)

    # ---- Finished models ----
    def _model(self, slug):
        model = next((m for m in self.models if m['slug'] == slug), None)
        if model is None:
            raise ValueError('没有这个模型。')
        return model

    def forget(self, slug):
        """Drop a model from the list. A copy in the user's Kaggle storage or on disk stays."""
        with self.lock:
            if self.busy:
                raise ValueError('模型工坊正在运行，请稍后再试。')
            self.models.remove(self._model(slug))
            self._save()
        return self.status()

    def unupload(self, slug, account):
        """Delete an uploaded original from the user's Kaggle storage."""
        with self.lock:
            if self.busy:
                raise ValueError('模型工坊正在运行，请稍后再试。')
            source = next((s for s in self.sources if s['slug'] == slug and s['account'] == account), None)
        if source is None:
            raise ValueError('这个模型属于另一个 Kaggle 账号，请先切换账号。' if any(s['slug'] == slug for s in self.sources) else '没有这个模型。')
        self.core.backend.workshop_unupload(slug)
        with self.lock:
            self.sources = [s for s in self.sources if s is not source]
            self._save()
        return self.status()

    def keep(self, slug, how, account):
        """Save a finished model to the user's private Kaggle storage or to this computer."""
        if how not in ('kaggle', 'computer'):
            raise ValueError('保存方式无效。')
        with self.lock:
            if self.busy:
                raise ValueError('模型工坊正在运行，请稍后再试。')
            model = self._model(slug)
            if not model['account']:
                raise ValueError('这个模型已经在这台电脑上了。')
            if model['account'] != account:
                raise ValueError('这个模型属于另一个 Kaggle 账号，请先切换账号。')
            if not model['session']:
                raise ValueError('这个模型已随会话释放，无法再保存。')
            if model['bytes'] and how == 'computer':
                import shutil
                folder = download_folder(self.path.parent)
                if shutil.disk_usage(folder).free < model['bytes'] + 1e9:
                    raise ValueError('这台电脑的磁盘空间不够，需要约 %.0f GB。' % (model['bytes'] / 1e9 + 1))
            self.task = {'slug': slug, 'how': how, 'state': 'running', 'message': '正在准备', 'percent': None}
            threading.Thread(target=self._keep, args=(dict(model), how), daemon=True).start()
        return self.status()

    def _keep(self, model, how):
        backend, slug = self.core.backend, model['slug']

        def notify(event):
            with self.lock:
                self.task.update(message=event.get('message') or self.task['message'], percent=event.get('percent'))
        try:
            if how == 'kaggle':
                backend.workshop_save(slug, notify)
                change = {'saved': True}
                message = '已保存到你的 Kaggle 私有数据集。'
            else:
                target = download_folder(self.path.parent) / (slug + '.gguf')
                partial = target.with_suffix('.partial')
                with open(partial, 'wb') as out:
                    while out.tell() < model['bytes']:
                        if self.core.stopping.is_set():
                            raise RuntimeError('下载已中断。')
                        out.write(backend.workshop_read(slug, out.tell(), DOWNLOAD_CHUNK))
                        notify({'message': '正在下载 %.1f / %.1f GB' % (out.tell() / 1e9, model['bytes'] / 1e9), 'percent': round(100 * out.tell() / model['bytes'], 1)})
                partial.replace(target)
                change = {'file': str(target)}
                message = '已下载到 %s' % target
            with self.lock:
                self._model(slug).update(change)
                self.task.update(state='complete', message=message, percent=100)
                self._save()
        except Exception as error:
            if isinstance(error, SessionEnded):
                self.session_gone()
            text = str(error)
            plain = isinstance(error, (ValueError, RuntimeError)) and text and 'http' not in text.lower()
            with self.lock:
                self.task.update(state='error', message=text if plain else '保存失败，请检查网络后重试。', percent=None)
        finally:
            self.core.workshop_ended()


def download_folder(fallback):
    downloads = Path.home() / 'Downloads'
    folder = downloads / 'CC Media Studio' if downloads.is_dir() else Path(fallback) / 'models'
    folder.mkdir(parents=True, exist_ok=True)
    return folder
