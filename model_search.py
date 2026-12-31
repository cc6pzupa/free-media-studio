"""Find original chat models on Hugging Face that the model workshop can change.

Runs on this computer, so models can be browsed before a Kaggle session starts.
Only public model names and numbers are read. What is sent: the text typed in the search,
and for a model folder its name, to find the same model there.
"""
import hashlib
import json
import re
import threading
import time
import urllib.parse
from pathlib import Path

import requests

HF = 'https://huggingface.co'
# The workshop's limits: remote_workshop.MAX_WEIGHT_BYTES, and the layer names it knows.
MAX_WEIGHT_BYTES = 33e9
# Structures checked with the workshop's own editing code. Models that need an image
# class of their own (Qwen-VL, GLM-V, Ministral 3) do not load there.
FAMILIES = ('qwen2', 'qwen3', 'qwen3_5', 'llama', 'mistral', 'gemma2', 'gemma3', 'gemma3_text', 'gemma4', 'gemma4_unified',
            'phi3', 'glm', 'glm4', 'granite', 'olmo2', 'olmo3', 'smollm3', 'exaone4')
MIN_PARAMETERS = 3e8  # smaller ones are test files
WIDTH = {'F64': 8, 'I64': 8, 'F32': 4, 'I32': 4, 'U32': 4, 'F16': 2, 'BF16': 2, 'I16': 2}
QUANTIZED = re.compile(r'(?i)(^|[-_./])(gguf|awq|gptq|bnb|mlx|exl2|exl3|onnx|nf4|fp8|int4|int8|w4a16|w8a8|[2-8]-?bit)($|[-_./])')
UNCENSORED = re.compile(r'(?i)ablit|obliter|uncensor|heretic|derestrict|unfiltered|jailbr')
UNTUNED = re.compile(r'(?i)[-_]base$')
CACHE_SECONDS = 600
SHOWN = 30

_cache, _lock = {}, threading.Lock()


def _get(url):
    # requests brings its own certificates: the packaged apps have no others.
    response = requests.get(url, headers={'User-Agent': 'cc-media-studio'}, timeout=(8, 20))
    response.raise_for_status()
    return response.json()


def _patient(url):
    """Like _get, but waits when Hugging Face limits requests: an answer saves a long upload."""
    for attempt in range(4):
        try:
            return _get(url)
        except requests.HTTPError as error:
            if error.response is None or error.response.status_code != 429 or attempt == 3:
                raise
            headers = error.response.headers
            wait = re.search(r't=(\d+)', headers.get('RateLimit') or '') or re.match(r'(\d+)$', headers.get('Retry-After') or '')
            time.sleep(min(60, int(wait.group(1)) + 1 if wait else 5 * 2 ** attempt))


def usable(item):
    """What the page shows about a model, or None when the workshop cannot use it."""
    name, tags = item.get('id') or '', item.get('tags') or []
    config, weights = item.get('config') or {}, item.get('safetensors') or {}
    family = str(config.get('model_type') or '').lower()
    counts = weights.get('parameters') or {}
    if item.get('gated') or not counts or family not in FAMILIES:
        return None
    if config.get('quantization_config') or QUANTIZED.search(name) or UNTUNED.search(name) or 'peft' in tags or 'custom_code' in tags:
        return None
    size = sum(count * WIDTH.get(kind, 1) for kind, count in counts.items())
    parameters = weights.get('total') or sum(counts.values())
    if parameters < MIN_PARAMETERS or size > MAX_WEIGHT_BYTES:
        return None
    return {'id': name, 'parameters': parameters, 'bytes': size,
            'downloads': item.get('downloads') or 0, 'uncensored': bool(UNCENSORED.search(name))}


def search(text='', get=None):
    """Usable models matching the text, most downloaded first; popular ones for no text."""
    text = ' '.join(str(text).split())[:100]
    with _lock:
        saved = _cache.get(text.lower())
    if saved and time.time() - saved[0] < CACHE_SECONDS:
        return saved[1]
    query = [('sort', 'downloads'), ('direction', '-1'), ('limit', '200'), ('filter', 'safetensors'), ('filter', 'conversational')]
    query += [('expand', field) for field in ('safetensors', 'config', 'gated', 'downloads', 'tags')]
    if text:
        query.append(('search', text))
    try:
        found = (get or _get)(HF + '/api/models?' + urllib.parse.urlencode(query))
    except (OSError, ValueError):  # requests' errors are OSErrors
        raise RuntimeError('这台电脑连不上 Hugging Face，暂时不能搜索。可以直接填完整的模型名，模型由 Kaggle 下载，不受影响。') from None
    result = [model for model in map(usable, found) if model][:SHOWN]
    with _lock:
        if len(_cache) > 200:
            _cache.clear()
        _cache[text.lower()] = (time.time(), result)
    return result


# ---- The same model as in a folder ----
def _digest(path, git, step):
    """What Hugging Face lists for a file: SHA-256 for large files, git's own sum for small ones."""
    if git:
        data = Path(path).read_bytes()
        return hashlib.sha1(b'blob %d\0' % len(data) + data).hexdigest()
    total = hashlib.sha256()
    with open(path, 'rb') as handle:
        while True:
            piece = handle.read(8 * 1024 * 1024)
            if not piece:
                return total.hexdigest()
            step(len(piece))
            total.update(piece)


def published(folder, name, files, step=lambda count: None, get=None):
    """The public model that is byte for byte the one in the folder, or None.

    Kaggle can then download it itself, and nothing has to be uploaded. `files` are
    those an upload would send; a changed setting or tokenizer makes it another model."""
    get = get or _patient
    names = [name] if '/' in name else []
    try:
        original = json.loads((Path(folder) / 'config.json').read_text(encoding='utf-8')).get('_name_or_path')
        if isinstance(original, str) and re.fullmatch(r'[\w.-]+/[\w.-]+', original):
            names.append(original)
    except (OSError, ValueError, AttributeError):
        pass
    try:
        words = re.sub(r'[\s_]+', '-', name.split('/')[-1]).strip('-')
        found = get(HF + '/api/models?' + urllib.parse.urlencode([('search', words), ('sort', 'downloads'), ('direction', '-1'), ('limit', '10'), ('filter', 'safetensors')]))
        names += [item['id'] for item in found]
    except (OSError, ValueError, KeyError, TypeError):
        pass
    sizes = {p.name: p.stat().st_size for p in files}
    sums = {}
    for repo in list(dict.fromkeys(names))[:12]:
        if not re.fullmatch(r'[\w.-]+/[\w.-]+', repo):
            continue
        try:
            there = {f['path']: f for f in get(HF + '/api/models/%s/tree/main' % repo) if f.get('type') == 'file'}
            weights = {n for n in there if n.endswith('.safetensors')}
            if weights != {n for n in sizes if n.endswith('.safetensors')} or any(n not in there or there[n]['size'] != size for n, size in sizes.items()):
                continue
            if get(HF + '/api/models/' + repo).get('gated'):
                continue
            # Small files first: they settle most cases without reading the weights.
            for path in sorted(files, key=lambda p: sizes[p.name]):
                large = there[path.name].get('lfs')
                key = path.name, not large
                if key not in sums:
                    sums[key] = _digest(path, not large, step)
                if sums[key] != (large['oid'] if large else there[path.name]['oid']):
                    break
            else:
                return repo
        except (OSError, ValueError, KeyError, TypeError, AttributeError):
            continue
    return None
