"""Downloading a split GGUF build into one file (gguf_stream)."""
import os
import sys
import tempfile
import unittest

sys.path.insert(0, os.path.join(os.path.dirname(__file__), '..'))

try:
    import gguf
    import numpy as np
except ImportError:  # the client test job does not install gguf
    gguf = None

import gguf_stream


def shard(path, index, count, tensors):
    writer = gguf.GGUFWriter(path, 'qwen4')
    if index == 0:
        writer.add_uint32('qwen4.block_count', 2)
        writer.add_string('general.name', 'tiny')
        writer.add_array('tokenizer.ggml.tokens', ['a', 'b', 'c'])
    writer.add_uint16('split.no', index)
    writer.add_uint16('split.count', count)
    writer.add_int32('split.tensors.count', 3)
    for name, data, raw in tensors:
        writer.add_tensor(name, data, raw_dtype=raw)
    writer.write_header_to_file()
    writer.write_kv_data_to_file()
    writer.write_tensors_to_file()
    writer.close()


@unittest.skipIf(gguf is None, 'gguf not installed')
class MergeTest(unittest.TestCase):
    def test_header_reads_more_until_it_fits(self):
        with tempfile.TemporaryDirectory() as folder:
            path = os.path.join(folder, 'one.gguf')
            shard(path, 0, 1, [('w', np.ones((3, 4), np.float32), None)])
            data = open(path, 'rb').read()
            calls = []

            def read(start, length):
                calls.append(length)
                return data[start:start + length]
            header = gguf_stream.read_header(read, len(data), first=16)
            self.assertGreater(len(calls), 1)
            self.assertEqual([t[0] for t in header['tensors']], ['w'])
            self.assertEqual(header['data_start'] % header['alignment'], 0)

    def test_merge_keeps_metadata_and_every_tensor(self):
        rng = np.random.default_rng(0)
        a = rng.standard_normal((4, 32)).astype(np.float32)
        b = rng.standard_normal(8).astype(np.float16)
        q8 = gguf.quants.quantize(rng.standard_normal((2, 64)).astype(np.float32), gguf.GGMLQuantizationType.Q8_0)
        with tempfile.TemporaryDirectory() as folder:
            first = os.path.join(folder, 'm-00001-of-00002.gguf')
            second = os.path.join(folder, 'm-00002-of-00002.gguf')
            shard(first, 0, 2, [('blk.0.w', a, None)])
            shard(second, 1, 2, [('blk.1.b', b, None), ('blk.1.q', q8, gguf.GGMLQuantizationType.Q8_0)])
            merged = os.path.join(folder, 'merged.gguf')
            def reader(path):
                def read(start, length):
                    with open(path, 'rb') as handle:
                        handle.seek(start)
                        return handle.read(length)
                return read
            sizes = [os.path.getsize(first), os.path.getsize(second)]
            seen = []
            gguf_stream.CHUNK, chunk = 7, gguf_stream.CHUNK  # many small ranges, written out of order
            self.addCleanup(setattr, gguf_stream, 'CHUNK', chunk)
            digest = gguf_stream.download_merged([reader(first), reader(second)], sizes, merged, workers=3,
                                                 progress=lambda done, total: seen.append((done, total)))
            import hashlib
            self.assertEqual(digest, hashlib.sha256(open(merged, 'rb').read()).hexdigest())
            self.assertEqual(seen[-1][0], seen[-1][1])
            reader = gguf.GGUFReader(merged)
            names = set(reader.fields)
            self.assertFalse(any(name.startswith('split.') for name in names))
            self.assertEqual(reader.fields['general.architecture'].contents(), 'qwen4')
            self.assertEqual(reader.fields['qwen4.block_count'].contents(), 2)
            self.assertEqual(reader.fields['tokenizer.ggml.tokens'].contents(), ['a', 'b', 'c'])
            tensors = {t.name: t for t in reader.tensors}
            self.assertEqual(list(tensors), ['blk.0.w', 'blk.1.b', 'blk.1.q'])
            np.testing.assert_array_equal(tensors['blk.0.w'].data, a)
            np.testing.assert_array_equal(tensors['blk.1.b'].data, b)
            self.assertEqual(tensors['blk.1.q'].tensor_type, gguf.GGMLQuantizationType.Q8_0)
            np.testing.assert_array_equal(np.asarray(tensors['blk.1.q'].data).reshape(-1), q8.reshape(-1))
            self.assertEqual([int(x) for x in tensors['blk.1.q'].shape], [64, 2])


if __name__ == '__main__':
    unittest.main()
