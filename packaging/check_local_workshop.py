"""Abliterate a small real model on this computer, from installing the tools to the GGUF.

    python packaging/check_local_workshop.py <work folder> [model]
"""
import json
import sys
import threading
import time
from pathlib import Path
from types import SimpleNamespace

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import local_workshop  # noqa: E402
import workshop  # noqa: E402

folder, model = Path(sys.argv[1]).resolve(), sys.argv[2] if len(sys.argv) > 2 else 'Qwen/Qwen3-0.6B'
folder.mkdir(parents=True, exist_ok=True)
workshop.download_folder = lambda fallback: folder
print(local_workshop.hardware(), flush=True)
space = workshop.Workshop(SimpleNamespace(stopping=threading.Event()), folder / 'app data', interval=1)


def run(**source):
    space.start(dict({'kind': 'abliterate', 'where': 'local', 'mode': 'all', 'test_math': False}, **source))
    phase = None
    while space.busy:
        job = space.status()['job']
        if job['phase'] != phase:
            phase = job['phase']
            print('%4ds %s %s' % (time.time() - job['started'], phase, job['message']), flush=True)
        time.sleep(1)
    job = space.status()['job']
    print(json.dumps({key: job.get(key) for key in ('state', 'message', 'device', 'baseline', 'result')}, ensure_ascii=False), flush=True)
    if job['state'] != 'complete':
        for log in (folder / 'app data').rglob('*.txt'):
            if log.name == 'log.txt':
                print(log.read_text(encoding='utf-8', errors='replace')[-5000:])
        for log in (folder / 'app data').rglob('install.log'):
            print(log.read_text(encoding='utf-8', errors='replace')[-3000:])
        raise SystemExit(1)
    print({side: job['score'][side] for side in ('before', 'after')}, flush=True)
    assert Path(job['result']['file']).read_bytes()[:4] == b'GGUF'
    assert job['score']['after']['refusal'] < job['score']['before']['refusal'] / 2
    return job


run(model=model)
# The kept download is listed; as a folder it must work too and stay as it is.
found = local_workshop.installed(folder / 'app data' / 'workshop')
original = next(Path(m['path']) for m in found if m['name'] == model)
before = {p.name: (p.stat().st_size, p.stat().st_mtime_ns) for p in original.iterdir() if p.is_file()}
run(path=str(original), name='from-folder')
assert before == {p.name: (p.stat().st_size, p.stat().st_mtime_ns) for p in original.iterdir() if p.is_file()}
assert not (folder / 'app data' / 'workshop' / 'source').exists()
print('Local workshop check passed')
