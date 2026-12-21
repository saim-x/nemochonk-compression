import hashlib
import shutil
import struct
import subprocess
import sys
import tempfile
import unittest
from pathlib import Path
from unittest import mock

import gguf
import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "scripts"))
from upgrade import LIMIT, MAGIC, OP, apply, pack  # noqa: E402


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
            self.assertEqual(list(Path(td).glob("*.upgrade.partial")), [])

    def test_truncated_headers_raise_eof_and_leave_no_partial(self):
        with tempfile.TemporaryDirectory() as td:
            src, dst, patch = [Path(td) / s for s in ("src.gguf", "dst.gguf", "p.ncd")]
            model(src, [1, 3])
            model(dst, [0, 1, 2, 3])
            sha = hashlib.sha256(dst.read_bytes()).hexdigest()
            pack(src, dst, patch)
            full_patch = patch.read_bytes()
            for cut in (0, 3, 10, 40, 70, 75):
                bad = Path(td) / f"trunc_{cut}.ncd"
                out = Path(td) / f"out_{cut}.gguf"
                bad.write_bytes(full_patch[:cut])
                with self.assertRaises(EOFError):
                    apply(src, bad, out, sha)
                self.assertFalse(out.exists())
                self.assertEqual(list(Path(td).glob("*.upgrade.partial")), [])

    def test_parser_bounds_magic_and_cleanup(self):
        with tempfile.TemporaryDirectory() as td:
            src = Path(td) / "src.bin"
            src.write_bytes(b"0123456789abcdef")
            src_sha = hashlib.sha256(src.read_bytes()).digest()
            target_bytes = b"01234567"
            dst_sha = hashlib.sha256(target_bytes).digest()
            dst_hex = dst_sha.hex()

            # 1. Bad magic
            bad_magic = Path(td) / "bad_magic.ncd"
            bad_magic.write_bytes(b"NOPE" + src_sha + dst_sha + struct.pack("<Q", 8))
            with self.assertRaisesRegex(ValueError, "magic"):
                apply(src, bad_magic, Path(td) / "o1", dst_hex, min_free_bytes=0)

            # 2. Source offset out of bounds (offset + size > base_size)
            oob = Path(td) / "oob.ncd"
            oob.write_bytes(MAGIC + src_sha + dst_sha + struct.pack("<Q", 8) + OP.pack(12, 8))
            o2 = Path(td) / "o2"
            with self.assertRaisesRegex(ValueError, "out of bounds"):
                apply(src, oob, o2, dst_hex, min_free_bytes=0)
            self.assertFalse(o2.exists())
            self.assertEqual(list(Path(td).glob("*.upgrade.partial")), [])

            # 3. Negative offset < -1
            neg = Path(td) / "neg.ncd"
            neg.write_bytes(MAGIC + src_sha + dst_sha + struct.pack("<Q", 8) + OP.pack(-2, 8))
            with self.assertRaisesRegex(ValueError, "Invalid patch operation"):
                apply(src, neg, Path(td) / "o3", dst_hex, min_free_bytes=0)

            # 4. Zero-size or > remaining or > LIMIT operation
            for label, op_size in (("zero", 0), ("gt_rem", 9), ("gt_lim", LIMIT + 1)):
                p = Path(td) / f"{label}.ncd"
                p.write_bytes(
                    MAGIC + src_sha + dst_sha + struct.pack("<Q", 8) + OP.pack(-1, op_size)
                )
                with self.assertRaisesRegex(ValueError, "Invalid patch operation"):
                    apply(src, p, Path(td) / f"o_{label}", dst_hex, min_free_bytes=0)

            # 5. Truncated literal payload cleans up temp file
            trunc_lit = Path(td) / "trunc_lit.ncd"
            trunc_lit.write_bytes(
                MAGIC + src_sha + dst_sha + struct.pack("<Q", 8) + OP.pack(-1, 8) + b"123"
            )
            o5 = Path(td) / "o5"
            with self.assertRaises(EOFError):
                apply(src, trunc_lit, o5, dst_hex, min_free_bytes=0)
            self.assertFalse(o5.exists())
            self.assertEqual(list(Path(td).glob("*.upgrade.partial")), [])

            # 6. Zero output size in header
            zero_out = Path(td) / "zero_out.ncd"
            zero_out.write_bytes(MAGIC + src_sha + dst_sha + struct.pack("<Q", 0))
            with self.assertRaisesRegex(ValueError, "Invalid output size"):
                apply(src, zero_out, Path(td) / "o6", dst_hex, min_free_bytes=0)

            # 7. Target colliding with source or patch rejected
            good = Path(td) / "good.ncd"
            good.write_bytes(MAGIC + src_sha + dst_sha + struct.pack("<Q", 8) + OP.pack(0, 8))
            with self.assertRaises(FileExistsError):
                apply(src, good, src, dst_hex, min_free_bytes=0)

            # 8. Insufficient disk space rejected cleanly
            o8 = Path(td) / "o8"
            fake_usage = shutil._ntuple_diskusage(100, 99, 1)
            with mock.patch("upgrade.shutil.disk_usage", return_value=fake_usage):
                with self.assertRaisesRegex(ValueError, "Insufficient free space"):
                    apply(src, good, o8, dst_hex, min_free_bytes=1024)
            self.assertFalse(o8.exists())
            self.assertEqual(list(Path(td).glob("*.upgrade.partial")), [])

    def test_expected_source_and_patch_manifest_enforcement_and_cli(self):
        with tempfile.TemporaryDirectory() as td:
            td_path = Path(td)
            src = td_path / "NemoChonk-160E-Q3_K-Q4_K_M-v3.gguf"
            dst = td_path / "NemoChonk-192E-Q3_K-Q4_K_M-v3.gguf"
            patch = td_path / "160-to-192-v3.ncd"
            out = td_path / "out" / dst.name
            manifest = td_path / "SHA256SUMS"

            model(src, [1, 3])
            model(dst, [0, 1, 2, 3])
            pack(src, dst, patch)

            src_sha = hashlib.sha256(src.read_bytes()).hexdigest()
            dst_sha = hashlib.sha256(dst.read_bytes()).hexdigest()
            patch_sha = hashlib.sha256(patch.read_bytes()).hexdigest()

            manifest.write_text(
                f"{src_sha}  {src.name}\n"
                f"{dst_sha}  {dst.name}\n"
                f"{patch_sha}  upgrades/{patch.name}\n",
                encoding="utf-8",
            )

            # Wrong expected_source rejected even before reading patch
            with self.assertRaisesRegex(ValueError, "Source SHA-256 mismatch"):
                apply(
                    src,
                    patch,
                    out,
                    dst_sha,
                    expected_source="1" * 64,
                    expected_patch=patch_sha,
                    min_free_bytes=0,
                )

            # Wrong expected_patch rejected before parsing patch
            with self.assertRaisesRegex(ValueError, "Patch SHA-256 mismatch"):
                apply(
                    src,
                    patch,
                    out,
                    dst_sha,
                    expected_source=src_sha,
                    expected_patch="2" * 64,
                    min_free_bytes=0,
                )

            # CLI apply with --manifest succeeds and produces byte-exact file
            res = subprocess.run(
                [
                    sys.executable,
                    str(ROOT / "scripts" / "upgrade.py"),
                    "apply",
                    str(src),
                    str(out),
                    str(patch),
                    "--manifest",
                    str(manifest),
                ],
                capture_output=True,
                text=True,
                check=False,
            )
            self.assertEqual(res.returncode, 0, res.stderr + res.stdout)
            self.assertEqual(out.read_bytes(), dst.read_bytes())

            # CLI apply with --manifest rejects missing source entry
            no_src_manifest = td_path / "NO_SRC_SUMS"
            no_src_manifest.write_text(
                f"{dst_sha}  {dst.name}\n{patch_sha}  upgrades/{patch.name}\n",
                encoding="utf-8",
            )
            res_nosrc = subprocess.run(
                [
                    sys.executable,
                    str(ROOT / "scripts" / "upgrade.py"),
                    "apply",
                    str(src),
                    str(td_path / "out_nosrc" / dst.name),
                    str(patch),
                    "--manifest",
                    str(no_src_manifest),
                ],
                capture_output=True,
                text=True,
                check=False,
            )
            self.assertNotEqual(res_nosrc.returncode, 0)
            self.assertIn("Source", res_nosrc.stderr)

            # CLI apply with --manifest rejects missing patch entry
            no_patch_manifest = td_path / "NO_PATCH_SUMS"
            no_patch_manifest.write_text(
                f"{src_sha}  {src.name}\n{dst_sha}  {dst.name}\n",
                encoding="utf-8",
            )
            res_nopatch = subprocess.run(
                [
                    sys.executable,
                    str(ROOT / "scripts" / "upgrade.py"),
                    "apply",
                    str(src),
                    str(td_path / "out_nopatch" / dst.name),
                    str(patch),
                    "--manifest",
                    str(no_patch_manifest),
                ],
                capture_output=True,
                text=True,
                check=False,
            )
            self.assertNotEqual(res_nopatch.returncode, 0)
            self.assertIn("Patch", res_nopatch.stderr)

            # Pack onto an already-existing delta fails cleanly without clobbering
            with self.assertRaises(FileExistsError):
                pack(src, dst, patch)


if __name__ == "__main__":
    unittest.main()
