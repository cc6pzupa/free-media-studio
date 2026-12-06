"""Download a GGUF build from Hugging Face straight into one file, joining split builds.

Large models are published in split files (name-00001-of-00002.gguf) that Ollama
cannot pull. Downloading the parts and merging them needs twice the model's size on
disk, and importing into Ollama a third copy; a Kaggle session has about 73 GB. Here
only the headers are read first: the merged file's layout is then known, and every
part's tensor data is fetched with HTTP range requests and written at its final
place in one file, which becomes the Ollama blob. Peak disk use is the model's size.

Runs inside the Kaggle kernel; imported by remote_llm. Standard library only.
"""
import hashlib
import os
import struct
import threading
import time
import urllib.request
from concurrent.futures import ThreadPoolExecutor

GGUF_MAGIC = b'GGUF'
# GGUF value types: fixed sizes; 8 is a string, 9 an array.
_SIZES = {0: 1, 1: 1, 2: 2, 3: 2, 4: 4, 5: 4, 6: 4, 7: 1, 10: 8, 11: 8, 12: 8}
STRING, ARRAY, UINT32 = 8, 9, 4
CHUNK = 64 * 2**20


class NeedMore(Exception):
    """The header goes past the bytes read so far."""


class _Cursor:
    def __init__(self, data):
        self.data, self.pos = data, 0

    def take(self, n):
        if self.pos + n > len(self.data):
            raise NeedMore()
        out = self.data[self.pos:self.pos + n]
        self.pos += n
        return out

    def u32(self):
        return struct.unpack('<I', self.take(4))[0]

    def u64(self):
        return struct.unpack('<Q', self.take(8))[0]

    def string(self):
        return self.take(self.u64()).decode('utf-8', errors='replace')

    def skip_value(self, vtype):
        if vtype == STRING:
            self.take(self.u64())
        elif vtype == ARRAY:
            inner, count = self.u32(), self.u64()
            if inner in _SIZES:
                self.take(_SIZES[inner] * count)
            else:
                for _ in range(count):
                    self.skip_value(inner)
        elif vtype in _SIZES:
            self.take(_SIZES[vtype])
        else:
            raise ValueError('Unknown GGUF value type %d' % vtype)


def parse_header(data):
    """Metadata and tensor table of a GGUF file from its first bytes.

    Returns {'version', 'kv': [(key, raw_bytes)], 'alignment', 'tensors':
    [(name, dims, ggml_type, offset)], 'data_start'}; raises NeedMore when the
    bytes end inside the header.
    """
    cur = _Cursor(data)
    if cur.take(4) != GGUF_MAGIC:
        raise ValueError('Not a GGUF file')
    version = cur.u32()
    if version < 2:
        raise ValueError('GGUF version %d is not supported' % version)
    n_tensors, n_kv = cur.u64(), cur.u64()
    kv, alignment = [], 32
    for _ in range(n_kv):
        start = cur.pos
        key = cur.string()
        vtype = cur.u32()
        value_at = cur.pos
        cur.skip_value(vtype)
        if key == 'general.alignment' and vtype == UINT32:
            alignment = struct.unpack('<I', data[value_at:value_at + 4])[0]
        kv.append((key, bytes(data[start:cur.pos])))
    tensors = []
    for _ in range(n_tensors):
        name = cur.string()
        dims = [cur.u64() for _ in range(cur.u32())]
        ggml_type = cur.u32()
        tensors.append((name, dims, ggml_type, cur.u64()))
    data_start = _align(cur.pos, alignment)
    return {'version': version, 'kv': kv, 'alignment': alignment, 'tensors': tensors, 'data_start': data_start}


def _align(n, alignment):
    return n + (-n % alignment)


def _string(text):
    raw = text.encode()
    return struct.pack('<Q', len(raw)) + raw


def layout(headers, sizes):
    """The merged file: its header bytes and where each part's tensor data goes.

    headers: parse_header() of each part in order; sizes: each part's file size.
    Returns (header_bytes, [(part, source_start, length, destination)], total_size).
    The first part's metadata is kept without the split.* keys.
    """
    alignment = headers[0]['alignment']
    kv = [raw for key, raw in headers[0]['kv'] if not key.startswith('split.')]
    bases, base = [], 0
    for header, size in zip(headers, sizes):
        bases.append(base)
        base = _align(base + size - header['data_start'], alignment)
    table = b''
    for header, part_base in zip(headers, bases):
        for name, dims, ggml_type, offset in header['tensors']:
            table += _string(name) + struct.pack('<I', len(dims)) + b''.join(struct.pack('<Q', d) for d in dims)
            table += struct.pack('<IQ', ggml_type, part_base + offset)
    n_tensors = sum(len(header['tensors']) for header in headers)
    head = GGUF_MAGIC + struct.pack('<IQQ', headers[0]['version'], n_tensors, len(kv)) + b''.join(kv) + table
    head += b'\0' * (-len(head) % alignment)
    segments = [(i, header['data_start'], size - header['data_start'], len(head) + part_base)
                for i, (header, size, part_base) in enumerate(zip(headers, sizes, bases))]
    last = segments[-1]
    return head, segments, last[3] + last[2]


def read_header(read_range, size, first=8 * 2**20):
    """parse_header() over a remote file, reading more until the header fits."""
    length = min(first, size)
    while True:
        try:
            return parse_header(read_range(0, length))
        except NeedMore:
            if length >= size:
                raise ValueError('Truncated GGUF header')
            length = min(size, length * 4)


def http_range(url, headers=None):
    """A read_range(start, length) for a URL, retried on network errors."""
    def read(start, length):
        for attempt in range(6):
            try:
                request = urllib.request.Request(url, headers=dict(headers or {}, Range='bytes=%d-%d' % (start, start + length - 1)))
                with urllib.request.urlopen(request, timeout=120) as response:
                    data = response.read()
                if len(data) != length:
                    raise IOError('Short read: %d of %d bytes' % (len(data), length))
                return data
            except Exception:
                if attempt == 5:
                    raise
                time.sleep(2 * (attempt + 1))
    return read


def download_merged(readers, sizes, path, workers=8, progress=None):
    """Write the merged GGUF of these parts to path; return its sha256 hex digest.

    readers: one read_range(start, length) per part, in order.
    """
    headers = [read_header(read, size) for read, size in zip(readers, sizes)]
    head, segments, total = layout(headers, sizes)
    jobs = []
    for part, source, length, destination in segments:
        for offset in range(0, length, CHUNK):
            jobs.append((part, source + offset, min(CHUNK, length - offset), destination + offset))
    done = [len(head)]
    lock = threading.Lock()
    fd = os.open(path, os.O_RDWR | os.O_CREAT | os.O_TRUNC, 0o644)
    try:
        os.ftruncate(fd, total)
        os.pwrite(fd, head, 0)

        def fetch(job):
            part, source, length, destination = job
            data = readers[part](source, length)
            os.pwrite(fd, data, destination)
            with lock:
                done[0] += length
                if progress:
                    progress(done[0], total)
        with ThreadPoolExecutor(workers) as pool:
            for _ in pool.map(fetch, jobs):
                pass
        os.fsync(fd)
    finally:
        os.close(fd)
    digest = hashlib.sha256()
    with open(path, 'rb') as handle:
        for block in iter(lambda: handle.read(16 * 2**20), b''):
            digest.update(block)
    return digest.hexdigest()
