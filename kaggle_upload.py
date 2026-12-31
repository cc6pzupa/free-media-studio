"""Bring a model folder on this computer to the user's own Kaggle account.

The files go to a private dataset, before a session starts, so the upload uses no GPU
time. Each file is sent in pieces and an interrupted upload goes on where it stopped,
also after the app was closed. The same model is uploaded once. The session later gets
short-lived download links instead of the account's key.
"""
import hashlib
import json
import os
import re
import threading
import time
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import requests

PIECE = 16 * 1024 * 1024  # Google asks for multiples of 256 KB
DATASETS = 'datasets.DatasetApiService'
TOGETHER = 4  # files sent at the same time: a long line to Google is slow for one


def model_files(folder):
    from local_workshop import weight_files
    small = [p for p in sorted(Path(folder).iterdir()) if p.suffix in ('.json', '.txt', '.model', '.jinja') and p.is_file() and 0 < p.stat().st_size < 200e6
             and p.name not in ('dataset-metadata.json', 'kernel-metadata.json', 'model-metadata.json')]
    return small + weight_files(folder)


def dataset_name(name, files):
    """The same files give the same name, so they are found again."""
    mark = hashlib.sha256(json.dumps([[p.name, p.stat().st_size, p.stat().st_mtime_ns if p.stat().st_size > 1e6 else p.read_bytes().hex()] for p in files]).encode()).hexdigest()[:10]
    return 'cc-source-%s-%s' % (re.sub(r'[^a-z0-9]+', '-', name.lower()).strip('-')[:24].strip('-') or 'model', mark)


class Uploader:
    def __init__(self, backend, store, stop, progress):
        self.backend, self.store, self.stop, self.progress = backend, Path(store), stop, progress
        self.failed, self.lock, self.calls = threading.Event(), threading.RLock(), threading.Lock()
        self.saved = self._read_store()  # {dataset: {file: started upload}}

    def _pause(self, seconds):
        from local_workshop import Stopped
        if self.stop.wait(seconds):
            raise Stopped
        if self.failed.is_set():
            raise RuntimeError('上传中断了。')

    def _call(self, service, method, body, tries=6):
        """Kaggle answers 429 when asked too often: wait as long as it says, up to 20 minutes."""
        failures, limited, deadline = 0, 0, time.time() + 1200
        while True:
            self._pause(0)
            try:
                with self.calls:
                    return self.backend._call(service, method, body)
            except Exception as error:
                status = getattr(error, 'status', None)
                if status == 429 and time.time() < deadline:
                    limited += 1
                    if limited > 1:
                        self.progress({'phase': 'upload', 'message': 'Kaggle 暂时限制了请求次数，会自动重试', 'percent': None})
                    self._pause(max(error.retry_after or 0, min(90, 10 * 2 ** (limited - 1))) + 2)
                    continue
                failures += 1
                if failures >= tries or not (status in (500, 502, 503, 504) or status is None and isinstance(error, RuntimeError)):
                    raise
                self._pause(min(60, 5 * 2 ** (failures - 1)))

    # ---- Pieces ----
    def _read_store(self):
        try:
            return json.loads(self.store.read_text(encoding='utf-8'))
        except (OSError, ValueError):
            return {}

    def _write_store(self):
        # The upload links work without a key: only this user may read them.
        with self.lock:
            self.store.parent.mkdir(parents=True, exist_ok=True)
            temporary = self.store.with_suffix('.tmp')
            with os.fdopen(os.open(temporary, os.O_CREAT | os.O_TRUNC | os.O_WRONLY, 0o600), 'w', encoding='utf-8') as handle:
                json.dump(self.saved, handle)
            temporary.replace(self.store)

    def _received(self, http, url, size):
        """Bytes that arrived already; None when the upload has expired."""
        answer = http.put(url, data=b'', headers={'Content-Range': 'bytes */%d' % size}, timeout=(20, 60))
        if answer.status_code in (200, 201):
            return size
        if answer.status_code == 308:
            match = re.search(r'-(\d+)$', answer.headers.get('Range') or '')
            return int(match.group(1)) + 1 if match else 0
        if answer.status_code in (404, 410):
            return None
        raise requests.HTTPError('upload state %d' % answer.status_code)

    def _start(self, path):
        answer = self._call('blobs.BlobApiService', 'StartBlobUpload', {'type': 'DATASET', 'name': path.name, 'contentLength': path.stat().st_size,
                                                                        'lastModifiedEpochSeconds': int(path.stat().st_mtime)})
        return {'url': answer['createUrl'], 'token': answer['token'], 'at': time.time()}

    def _send(self, path, started, report):
        """Upload one file and return its token."""
        size, item, http = path.stat().st_size, started.get(path.name), requests.Session()
        # Kaggle's links are valid for a week.
        if not item or time.time() - item['at'] > 6 * 86400:
            item, done = self._start(path), 0
            with self.lock:
                started[path.name] = item
            self._write_store()
        else:
            done = None  # ask how much arrived
        failures = 0
        with open(path, 'rb') as handle:
            while done is None or done < size:
                self._pause(0)
                try:
                    if done is None:
                        done = self._received(http, item['url'], size)
                        if done is None:
                            item, done = self._start(path), 0
                            with self.lock:
                                started[path.name] = item
                            self._write_store()
                        report(done, 0)
                        continue
                    handle.seek(done)
                    piece = handle.read(PIECE)
                    if not piece:
                        raise ValueError('上传时文件被改动了，请重新开始。')
                    before = done
                    answer = http.put(item['url'], data=piece, headers={'Content-Range': 'bytes %d-%d/%d' % (done, done + len(piece) - 1, size)}, timeout=(20, 300))
                    if answer.status_code in (200, 201):
                        done = size
                    elif answer.status_code == 308:
                        match = re.search(r'-(\d+)$', answer.headers.get('Range') or '')
                        done = int(match.group(1)) + 1 if match else 0
                    else:
                        raise requests.HTTPError('upload %d' % answer.status_code)
                    failures = 0
                    report(done, done - before)
                except requests.RequestException as error:
                    failures += 1
                    if failures > 12:
                        raise RuntimeError('上传中断了。已传的部分会保留，请检查网络后重新开始，会接着传。') from None
                    print('upload interrupted:', type(error).__name__, flush=True)
                    done = None
                    self.progress({'phase': 'upload', 'message': '网络中断，正在重试（已传的部分不会丢）', 'percent': None})
                    self._pause(min(60, 3 * failures))
        return item['token']

    # ---- The dataset ----
    def _status(self, slug):
        """'ready', another state, or None when there is no such dataset."""
        try:
            return str(self._call(DATASETS, 'GetDatasetStatus', {'ownerSlug': self.backend.user, 'datasetSlug': slug}).get('status') or '').lower()
        except Exception as error:
            if getattr(error, 'status', None) in (403, 404):
                return None
            raise

    def ensure(self, folder, name):
        """Name of the private dataset that holds the folder's model."""
        files = model_files(folder)
        slug, total = dataset_name(name, files), sum(p.stat().st_size for p in files)
        self.progress({'phase': 'upload', 'message': '正在检查这个模型是否已经传过', 'percent': None})
        status = self._status(slug)
        if status is None:
            started, arrived, moved, began = self.saved.setdefault(slug, {}), {}, [0], time.time()

            def send(path):
                def report(done, now):
                    with self.lock:
                        arrived[path.name] = done
                        moved[0] += now
                        sent, seconds = sum(arrived.values()), time.time() - began
                        left = '，约剩 %s' % duration((total - sent) * seconds / moved[0]) if moved[0] and seconds > 5 else ''
                        self.progress({'phase': 'upload', 'message': '正在把模型传到你的 Kaggle %.1f / %.1f GB%s' % (sent / 1e9, total / 1e9, left), 'percent': round(100 * sent / total, 1)})
                try:
                    return self._send(path, started, report)
                except BaseException:
                    self.failed.set()  # the other files stop too; what arrived is kept
                    raise
            with ThreadPoolExecutor(TOGETHER) as pool:
                tasks = [pool.submit(send, path) for path in files]
            errors = [task.exception() for task in tasks if task.exception()]
            if errors:
                # Files that only stopped because of another one say less.
                raise next((e for e in errors if str(e) != '上传中断了。'), errors[0])
            tokens = [task.result() for task in tasks]
            self.progress({'phase': 'upload', 'message': '上传完成，正在建立私有数据集', 'percent': None})
            made = self._call(DATASETS, 'CreateDataset', {'title': slug, 'slug': slug, 'ownerSlug': self.backend.user, 'licenseName': 'unknown', 'isPrivate': True,
                                                          'files': [{'token': token} for token in tokens]})
            if made.get('error') or made.get('status') == 'error':
                raise RuntimeError('Kaggle 没有接受这个模型，请检查账号是否验证了手机号、存储空间是否足够。')
            self.saved.pop(slug, None)
            self._write_store()
        deadline, wait = time.time() + 3600, 5
        while status != 'ready':
            if status in ('error', 'failed'):
                raise RuntimeError('Kaggle 处理这个模型时出错了，请到 Kaggle 的数据集页面删除 %s 后重试。' % slug)
            if time.time() > deadline:
                raise RuntimeError('Kaggle 还没处理完上传的模型，请稍后重新开始，不需要再传。')
            self.progress({'phase': 'upload', 'message': 'Kaggle 正在处理上传的文件', 'percent': None})
            self._pause(wait)
            wait = min(30, wait * 2)
            status = self._status(slug)
        about = self._call(DATASETS, 'GetDataset', {'ownerSlug': self.backend.user, 'datasetSlug': slug})
        if about.get('isPrivate') is not True:
            raise RuntimeError('数据集 %s 不是私有的，已停止。请到 Kaggle 上检查。' % slug)
        return slug, [(p.name, p.stat().st_size) for p in files]

    def links(self, slug, files):
        """Short-lived download links, so that the session needs no key."""
        result = []
        for name, size in files:
            for attempt in range(12):
                self._pause(0)
                answer = self.backend.http.post('https://api.kaggle.com/v1/%s/DownloadDataset' % DATASETS, timeout=(20, 60), allow_redirects=False,
                                                json={'ownerSlug': self.backend.user, 'datasetSlug': slug, 'fileName': name, 'raw': True})
                if answer.status_code != 429:
                    break
                wait = answer.headers.get('Retry-After') or ''
                self._pause(min(120, max(int(wait) if wait.isdigit() else 0, 10 * (attempt + 1))))
            url = answer.headers.get('Location') or ''
            if not url.startswith('https://'):
                raise RuntimeError('Kaggle 没有给出 %s 的下载链接，请稍后重试。' % name)
            result.append({'name': name, 'bytes': size, 'url': url})
        return result


def duration(seconds):
    minutes = max(1, round(seconds / 60))
    return '%d 分钟' % minutes if minutes < 90 else '%.1f 小时' % (minutes / 60)
