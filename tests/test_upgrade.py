import hashlib
import sys
import tempfile
import unittest
from pathlib import Path

import gguf
import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts"))
from upgrade import apply, pack


def model(path, ids):
    w = gguf.GGUFWriter(path, "nemochonk")
    w.add_uint32("nemochonk.expert_count", len(ids))
    data = np.arange(4096, dtype=np.float32).reshape(4, 16, 64)
    w.add_tensor("blk.3.ffn_up_exps.weight", data[ids])
    w.add_tensor("blk.3.ffn_gate_inp.weight", np.ones((len(ids), 8), np.float32))
    w.add_tensor("other.weight", data)
    w.write_header_to_file()
    w.write_kv_data_to_file()
    w.write_tensors_to_file()
    w.close()


class PatchTests(unittest.TestCase):
    def test_byte_identical_and_integrity(self):
        with tempfile.TemporaryDirectory() as td:
            src, dst, restored, patch = [Path(td) / s for s in ("a", "b", "c", "d")]
            model(src, [1, 3])
            model(dst, [0, 1, 2, 3])
            sha = hashlib.sha256(dst.read_bytes()).hexdigest()
            pack(src, dst, patch)
            self.assertLess(patch.stat().st_size, dst.stat().st_size)
            with self.assertRaises(ValueError):
                apply(dst, patch, restored, sha)
            with self.assertRaises(ValueError):
                apply(src, patch, restored, "0" * 64)
            apply(src, patch, restored, sha)
            self.assertEqual(dst.read_bytes(), restored.read_bytes())
            with self.assertRaises(FileExistsError):
                apply(src, patch, restored, sha)
            patch.write_bytes(patch.read_bytes() + b"corrupt")
            with self.assertRaises(ValueError):
                apply(src, patch, Path(td) / "failed", sha)
            self.assertFalse((Path(td) / "failed").exists())
