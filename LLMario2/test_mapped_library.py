"""Memory planning for Studio, without a model download or a live worker."""
import io
from pathlib import Path
import struct
import sys
import unittest
from unittest.mock import patch

import library
import portable

GiB = 1 << 30


class TensorTests(unittest.TestCase):
    def test_only_complete_expert_matrices_are_pageable(self):
        def string(value):
            return struct.pack("<Q", len(value)) + value
        header = (struct.pack("<4sIQQ", b"GGUF", 3, 1, 3)
                  + string(b"general.architecture") + struct.pack("<I", 8) + string(b"qwen4exp")
                  + string(b"qwen4exp.expert_count") + struct.pack("<II", 4, 256)
                  + string(b"qwen4exp.expert_used_count") + struct.pack("<II", 4, 8))
        for kind, block in [(18, 98), (21, 110), (22, 82), (23, 136)]:
            data = header + string(b"blk.0.ffn_gate_exps.weight") + struct.pack("<IQQQIQ", 3, 256, 1, 256, kind, 0)
            end = (len(data)+31)//32*32 + block*256
            def fields(size):
                return portable._read_fields(io.BytesIO(data), len(data), False, file_size=size)
            self.assertEqual(fields(end)["_pageable"], block*192)
            self.assertNotIn("_pageable", fields(end-1))
            self.assertNotIn("_pageable", fields(end+32))


@unittest.skipUnless(sys.platform=="darwin", "Studio uses macOS WebKit")
class StudioTests(unittest.TestCase):
    def test_low_ram_can_recover_without_rereading_the_file(self):
        from studio_host import model_row
        path = Path("model.gguf")
        model = dict(format="gguf", architecture="kimi-linear", size_bytes=28*GiB,
                     pageable_expert_bytes=20*GiB, shape=dict(n_layers=4, n_kv_heads=1, head_dim=64))
        with patch.object(library, "fingerprint", return_value=(1,)), patch.object(library, "read_model", return_value=model):
            entry = library.assess(path, 13*GiB, 8192, None, False, "auto")
        self.assertEqual(entry.status, "No room")
        options = dict(context=8192, device="auto")
        mapped = model_row(entry, options, 13*GiB)
        self.assertTrue(mapped["mapped"])
        self.assertEqual(mapped["context"], 8192)
        self.assertEqual(mapped["size"], 28*GiB)
        self.assertFalse(model_row(entry, options, 50*GiB)["mapped"])
        self.assertEqual(model_row(entry, options, GiB)["context"], 0)
        self.assertEqual(model_row(entry, dict(options, device="metal"), 13*GiB)["context"], 0)
        self.assertEqual(model_row(library.Entry(path,"Review","Missing shard"), options, 50*GiB)["context"], 0)
