"""Behavioral and security regression tests for fetch.py, start.ps1, run_3060.ps1, and serve_12gb.sh."""

import hashlib
import os
import platform
import re
import shutil
import subprocess
import sys
import tempfile
import unittest
import zipfile
from pathlib import Path
from types import SimpleNamespace
from unittest import mock

import gguf
import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "scripts"))
import fetch as fetch_mod  # noqa: E402
from upgrade import pack  # noqa: E402


def sha256_bytes(data: bytes) -> str:
    return hashlib.sha256(data).hexdigest()


def make_tiny_gguf(path: Path, ids: list[int]):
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


def find_bash() -> str | None:
    if platform.system() != "Windows":
        return shutil.which("bash")
    for candidate in (
        r"C:\Program Files\Git\bin\bash.exe",
        r"C:\Program Files\Git\usr\bin\bash.exe",
    ):
        if Path(candidate).is_file():
            return candidate
    return None


def find_pwsh() -> str | None:
    return shutil.which("pwsh")


class _FakeResponse:
    def __init__(self, status_code: int, chunks: list[bytes], headers: dict[str, str]):
        self.status_code = status_code
        self._chunks = chunks
        self.headers = headers

    def __enter__(self):
        return self

    def __exit__(self, exc_type, exc, tb):
        return False

    def iter_content(self, _chunk_size):
        for chunk in self._chunks:
            yield chunk


class FetchTests(unittest.TestCase):
    def test_offline_local_verification_skips_hub_for_160e_patch_and_192e(self):
        with tempfile.TemporaryDirectory() as td:
            td_path = Path(td)
            models = td_path / "models"
            upgrades = models / "upgrades"
            models.mkdir()
            upgrades.mkdir()

            f160 = models / "NemoChonk-160E-Q3_K-Q4_K_M-v3.gguf"
            f192 = models / "NemoChonk-192E-Q3_K-Q4_K_M-v3.gguf"
            patch = upgrades / "160-to-192-v3.ncd"
            f160.write_bytes(b"mock-160e-weights")
            f192.write_bytes(b"mock-192e-reconstructed")
            patch.write_bytes(b"mock-ncd-patch")

            manifest = td_path / "SHA256SUMS"
            manifest.write_text(
                f"{sha256_bytes(f160.read_bytes())}  {f160.name}\n"
                f"{sha256_bytes(f192.read_bytes())}  {f192.name}\n"
                f"{sha256_bytes(patch.read_bytes())}  upgrades/{patch.name}\n",
                encoding="utf-8",
            )

            with mock.patch(
                "huggingface_hub.HfApi", side_effect=AssertionError("Hub must not be queried")
            ):
                t1, rev1, _ = fetch_mod.fetch("owner/repo", f160.name, models, manifest)
                t2, rev2, _ = fetch_mod.fetch(
                    "owner/repo", f"upgrades/{patch.name}", upgrades, manifest
                )
                t3, rev3, _ = fetch_mod.fetch("owner/repo", f192.name, models, manifest)
                t4, rev4, _ = fetch_mod.fetch(
                    "owner/repo", f192.name, models, manifest, verify_only=True
                )

            self.assertEqual((t1, rev1), (f160, "local"))
            self.assertEqual((t2, rev2), (patch, "local"))
            self.assertEqual((t3, rev3), (f192, "local"))
            self.assertEqual((t4, rev4), (f192, "local"))

    def test_corrupt_local_file_fails_without_network_or_overwrite(self):
        with tempfile.TemporaryDirectory() as td:
            td_path = Path(td)
            models = td_path / "models"
            models.mkdir()
            target = models / "NemoChonk-192E-Q3_K-Q4_K_M-v3.gguf"
            target.write_bytes(b"corrupted-data")
            manifest = td_path / "SHA256SUMS"
            manifest.write_text(f"{'a' * 64}  {target.name}\n", encoding="utf-8")

            with mock.patch(
                "huggingface_hub.HfApi", side_effect=AssertionError("Hub must not be queried")
            ):
                with self.assertRaisesRegex(ValueError, "SHA-256 mismatch for local file"):
                    fetch_mod.fetch("owner/repo", target.name, models, manifest)
            self.assertEqual(target.read_bytes(), b"corrupted-data")

    def test_verify_only_requires_manifest_and_errors_when_missing(self):
        with tempfile.TemporaryDirectory() as td:
            td_path = Path(td)
            manifest = td_path / "SHA256SUMS"
            manifest.write_text(
                f"{'b' * 64}  NemoChonk-192E-Q3_K-Q4_K_M-v3.gguf\n", encoding="utf-8"
            )
            with self.assertRaisesRegex(ValueError, "--verify-only requires --manifest"):
                fetch_mod.fetch(
                    "owner/repo", "NemoChonk-192E-Q3_K-Q4_K_M-v3.gguf", td_path, verify_only=True
                )
            with self.assertRaises(FileNotFoundError):
                fetch_mod.fetch(
                    "owner/repo",
                    "NemoChonk-192E-Q3_K-Q4_K_M-v3.gguf",
                    td_path,
                    manifest,
                    verify_only=True,
                )

    def test_missing_hub_artifact_raises_clear_file_not_found(self):
        with tempfile.TemporaryDirectory() as td:
            td_path = Path(td)
            manifest = td_path / "SHA256SUMS"
            manifest.write_text(
                f"{'c' * 64}  NemoChonk-192E-Q3_K-Q4_K_M-v3.gguf\n", encoding="utf-8"
            )
            fake_api = mock.MagicMock()
            fake_api.model_info.return_value = SimpleNamespace(sha="deadbeef", siblings=[])

            with mock.patch("huggingface_hub.HfApi", return_value=fake_api):
                with self.assertRaisesRegex(FileNotFoundError, "not hosted"):
                    fetch_mod.fetch(
                        "owner/repo", "NemoChonk-192E-Q3_K-Q4_K_M-v3.gguf", td_path, manifest
                    )

    def test_hub_manifest_mismatch_rejected_before_download(self):
        with tempfile.TemporaryDirectory() as td:
            td_path = Path(td)
            manifest = td_path / "SHA256SUMS"
            manifest.write_text(f"{'a' * 64}  model.gguf\n", encoding="utf-8")
            sibling = SimpleNamespace(
                rfilename="model.gguf",
                size=16,
                lfs=SimpleNamespace(sha256="b" * 64),
            )
            fake_api = mock.MagicMock()
            fake_api.model_info.return_value = SimpleNamespace(sha="rev1", siblings=[sibling])

            with mock.patch("huggingface_hub.HfApi", return_value=fake_api):
                with mock.patch(
                    "fetch.requests.get", side_effect=AssertionError("Must not download")
                ):
                    with self.assertRaisesRegex(ValueError, "does not match release manifest"):
                        fetch_mod.fetch("owner/repo", "model.gguf", td_path, manifest)

    def test_resumable_download_and_corrupt_partial_cleanup(self):
        with tempfile.TemporaryDirectory() as td:
            td_path = Path(td)
            payload = b"hello-resumable-gguf-payload"
            digest = sha256_bytes(payload)
            manifest = td_path / "SHA256SUMS"
            manifest.write_text(f"{digest}  model.gguf\n", encoding="utf-8")

            sibling = SimpleNamespace(
                rfilename="model.gguf",
                size=len(payload),
                lfs=SimpleNamespace(sha256=digest),
            )
            fake_api = mock.MagicMock()
            fake_api.model_info.return_value = SimpleNamespace(sha="rev1", siblings=[sibling])

            # Seed partial download with first 6 bytes
            part = td_path / f"model.gguf.{digest[:16]}.partial"
            part.write_bytes(payload[:6])

            seen_ranges = []

            def fake_get(url, headers, stream, timeout):
                seen_ranges.append(headers["Range"])
                return _FakeResponse(
                    206,
                    [payload[6:14], payload[14:]],
                    {"Content-Range": f"bytes 6-{len(payload) - 1}/{len(payload)}"},
                )

            with (
                mock.patch("huggingface_hub.HfApi", return_value=fake_api),
                mock.patch("huggingface_hub.get_token", return_value=None),
                mock.patch(
                    "huggingface_hub.hf_hub_url", return_value="https://example.test/model.gguf"
                ),
                mock.patch("fetch.requests.get", side_effect=fake_get),
            ):
                target, rev, sha = fetch_mod.fetch(
                    "owner/repo", "model.gguf", td_path, manifest, min_free_bytes=0
                )

            self.assertEqual(seen_ranges, ["bytes=6-"])
            self.assertEqual(target.read_bytes(), payload)
            self.assertEqual((rev, sha), ("rev1", digest))
            self.assertFalse(part.exists())

            # Corrupt downloaded payload deletes partial and leaves no target
            td2 = Path(td) / "corrupt"
            td2.mkdir()
            bad_part = td2 / f"model.gguf.{digest[:16]}.partial"

            def fake_bad_get(url, headers, stream, timeout):
                return _FakeResponse(
                    206,
                    [b"X" * len(payload)],
                    {"Content-Range": f"bytes 0-{len(payload) - 1}/{len(payload)}"},
                )

            with (
                mock.patch("huggingface_hub.HfApi", return_value=fake_api),
                mock.patch("huggingface_hub.get_token", return_value=None),
                mock.patch(
                    "huggingface_hub.hf_hub_url", return_value="https://example.test/model.gguf"
                ),
                mock.patch("fetch.requests.get", side_effect=fake_bad_get),
            ):
                with self.assertRaisesRegex(ValueError, "SHA-256 mismatch for downloaded file"):
                    fetch_mod.fetch("owner/repo", "model.gguf", td2, manifest, min_free_bytes=0)
            self.assertFalse(bad_part.exists())
            self.assertFalse((td2 / "model.gguf").exists())

            # Oversized partial is removed and rejected clearly
            td3 = Path(td) / "oversized"
            td3.mkdir()
            big_part = td3 / f"model.gguf.{digest[:16]}.partial"
            big_part.write_bytes(b"Z" * (len(payload) + 10))
            with mock.patch("huggingface_hub.HfApi", return_value=fake_api):
                with self.assertRaisesRegex(ValueError, "exceeds expected size"):
                    fetch_mod.fetch("owner/repo", "model.gguf", td3, manifest, min_free_bytes=0)
            self.assertFalse(big_part.exists())

    def test_http_404_and_416_and_disk_space_and_manifest_validation(self):
        with tempfile.TemporaryDirectory() as td:
            td_path = Path(td)
            digest = "d" * 64
            manifest = td_path / "SHA256SUMS"
            manifest.write_text(f"{digest}  model.gguf\n", encoding="utf-8")
            sibling = SimpleNamespace(
                rfilename="model.gguf",
                size=100,
                lfs=SimpleNamespace(sha256=digest),
            )
            fake_api = mock.MagicMock()
            fake_api.model_info.return_value = SimpleNamespace(sha="rev1", siblings=[sibling])

            # HTTP 404 fails immediately (1 call, no 8x retry loop)
            calls = []

            def fake_404(url, headers, stream, timeout):
                calls.append(1)
                return _FakeResponse(404, [], {})

            with (
                mock.patch("huggingface_hub.HfApi", return_value=fake_api),
                mock.patch("huggingface_hub.get_token", return_value=None),
                mock.patch("huggingface_hub.hf_hub_url", return_value="https://example.test/m"),
                mock.patch("fetch.requests.get", side_effect=fake_404),
            ):
                with self.assertRaisesRegex(RuntimeError, "HTTP 404"):
                    fetch_mod.fetch("owner/repo", "model.gguf", td_path, manifest, min_free_bytes=0)
            self.assertEqual(len(calls), 1)

            # HTTP 416 removes stale partial and fails immediately
            part416 = td_path / f"model.gguf.{digest[:16]}.partial"
            part416.write_bytes(b"stale")
            with (
                mock.patch("huggingface_hub.HfApi", return_value=fake_api),
                mock.patch("huggingface_hub.get_token", return_value=None),
                mock.patch("huggingface_hub.hf_hub_url", return_value="https://example.test/m"),
                mock.patch(
                    "fetch.requests.get",
                    return_value=_FakeResponse(416, [], {}),
                ),
            ):
                with self.assertRaisesRegex(ValueError, "HTTP 416"):
                    fetch_mod.fetch("owner/repo", "model.gguf", td_path, manifest, min_free_bytes=0)
            self.assertFalse(part416.exists())

            # Repeated network errors do not leak raw request URLs or tokens
            with (
                mock.patch("huggingface_hub.HfApi", return_value=fake_api),
                mock.patch("huggingface_hub.get_token", return_value=None),
                mock.patch(
                    "huggingface_hub.hf_hub_url",
                    return_value="https://secret.example.test/file?sig=TOPSECRET",
                ),
                mock.patch(
                    "fetch.requests.get",
                    side_effect=fetch_mod.requests.ConnectionError(
                        "Failed https://secret.example.test/file?sig=TOPSECRET"
                    ),
                ),
                mock.patch("fetch.time.sleep", return_value=None),
            ):
                with self.assertRaises(RuntimeError) as ctx:
                    fetch_mod.fetch("owner/repo", "model.gguf", td_path, manifest, min_free_bytes=0)
                self.assertNotIn("TOPSECRET", str(ctx.exception))
                self.assertNotIn("secret.example.test", str(ctx.exception))

            # Insufficient disk space rejected before HTTP call
            fake_usage = shutil._ntuple_diskusage(100, 99, 1)
            with (
                mock.patch("huggingface_hub.HfApi", return_value=fake_api),
                mock.patch("fetch.shutil.disk_usage", return_value=fake_usage),
                mock.patch("fetch.requests.get", side_effect=AssertionError("Must not download")),
            ):
                with self.assertRaisesRegex(ValueError, "Insufficient free space"):
                    fetch_mod.fetch(
                        "owner/repo", "model.gguf", td_path, manifest, min_free_bytes=1024
                    )

            # Unsafe artifact names rejected
            with self.assertRaises(ValueError):
                fetch_mod._safe_target(td_path, "../escape")
            with self.assertRaises(ValueError):
                fetch_mod._safe_target(td_path, "dir/")

            # Malformed & conflicting manifest rejected
            bad_m = td_path / "BAD_SUMS"
            bad_m.write_text("not-a-valid-line\n", encoding="utf-8")
            with self.assertRaises(ValueError):
                fetch_mod.load_manifest(bad_m)
            dup_m = td_path / "DUP_SUMS"
            dup_m.write_text(f"{'a' * 64}  x.gguf\n{'b' * 64}  x.gguf\n", encoding="utf-8")
            with self.assertRaisesRegex(ValueError, "Conflicting"):
                fetch_mod.load_manifest(dup_m)


@unittest.skipUnless(
    platform.system() == "Windows" and find_pwsh(), "Requires Windows PowerShell 7 (pwsh)"
)
class WindowsLauncherTests(unittest.TestCase):
    def setUp(self):
        self.pwsh = find_pwsh()

    def _run_ps(self, script: Path, args: list[str], env: dict[str, str] | None = None):
        merged_env = os.environ.copy()
        if env:
            merged_env.update(env)
        return subprocess.run(
            [self.pwsh, "-NoProfile", "-ExecutionPolicy", "Bypass", "-File", str(script), *args],
            capture_output=True,
            text=True,
            env=merged_env,
            check=False,
        )

    def test_run_3060_validation_threads0_loopback_and_exit_code(self):
        with tempfile.TemporaryDirectory() as td:
            td_path = Path(td)
            fake_model = td_path / "m.gguf"
            fake_model.write_bytes(b"gguf")
            arg_log = td_path / "args.txt"
            fake_server = td_path / "mock-server.cmd"
            fake_server.write_text(
                f'@echo off\r\necho %* > "{arg_log}"\r\nexit /b %MOCK_EXIT%\r\n',
                encoding="ascii",
            )

            # -Threads 0 works (was previously rejected by ValidateRange(1,128)!)
            res = self._run_ps(
                ROOT / "scripts" / "run_3060.ps1",
                [
                    "-Model",
                    str(fake_model),
                    "-Server",
                    str(fake_server),
                    "-Threads",
                    "0",
                    "-CpuMoe",
                    "16",
                    "-CacheTypeK",
                    "q8_0",
                    "-CacheTypeV",
                    "q8_0",
                    "-Context",
                    "8192",
                    "-Port",
                    "8091",
                ],
                env={"MOCK_EXIT": "0"},
            )
            self.assertEqual(res.returncode, 0, res.stderr + res.stdout)
            cmdline = arg_log.read_text(encoding="utf-8")
            self.assertIn("--host 127.0.0.1", cmdline)
            self.assertIn("--port 8091", cmdline)
            self.assertIn("--n-cpu-moe 16", cmdline)
            self.assertIn("--cache-type-k q8_0", cmdline)
            self.assertIn("--cache-type-v q8_0", cmdline)

            # Propagates non-zero server exit code
            res_err = self._run_ps(
                ROOT / "scripts" / "run_3060.ps1",
                ["-Model", str(fake_model), "-Server", str(fake_server)],
                env={"MOCK_EXIT": "37"},
            )
            self.assertEqual(res_err.returncode, 37)

            # Invalid Port / Context / missing Model fail non-zero
            for bad_args in (
                ["-Model", str(fake_model), "-Server", str(fake_server), "-Port", "0"],
                ["-Model", str(fake_model), "-Server", str(fake_server), "-Context", "64"],
                ["-Model", str(td_path / "missing.gguf"), "-Server", str(fake_server)],
            ):
                r = self._run_ps(ROOT / "scripts" / "run_3060.ps1", bad_args)
                self.assertNotEqual(r.returncode, 0, f"Expected failure for {bad_args}")

    def test_start_ps1_rejects_bad_params_rogue_dll_and_corrupt_archive(self):
        with tempfile.TemporaryDirectory() as td:
            td_path = Path(td)
            # 1. Invalid port / context rejected by real start.ps1
            for bad_args in (
                ["-WorkDir", str(td_path / "w1"), "-Port", "70000"],
                ["-WorkDir", str(td_path / "w2"), "-Context", "100"],
                ["-WorkDir", str(td_path / "w3"), "-Variant", "bad"],
            ):
                r = self._run_ps(ROOT / "start.ps1", bad_args)
                self.assertNotEqual(r.returncode, 0)

            # 2. Rogue ggml-*.dll inside bin-rc1 rejected before launch
            wd_rogue = td_path / "w_rogue"
            (wd_rogue / "bin-rc1").mkdir(parents=True)
            (wd_rogue / "bin-rc1" / "ggml-evil.dll").write_bytes(b"evil")
            r_rogue = self._run_ps(ROOT / "start.ps1", ["-WorkDir", str(wd_rogue), "-RuntimeOnly"])
            self.assertNotEqual(r_rogue.returncode, 0)
            self.assertIn("Unexpected GGML backend DLL", r_rogue.stderr + r_rogue.stdout)

            # 3. Corrupt existing runtime archive rejected without silent overwrite
            wd_zip = td_path / "w_zip"
            wd_zip.mkdir()
            (wd_zip / "nemochonk-win-x64-avx2.zip").write_bytes(b"not-a-valid-zip")
            r_zip = self._run_ps(ROOT / "start.ps1", ["-WorkDir", str(wd_zip), "-RuntimeOnly"])
            self.assertNotEqual(r_zip.returncode, 0)
            self.assertIn("SHA-256 mismatch for existing archive", r_zip.stderr + r_zip.stdout)

    def test_start_ps1_192e_first_and_second_launch_offline_and_digest_failures(self):
        """Mock end-to-end Windows launch exercising real start.ps1 logic offline for 192E."""
        with tempfile.TemporaryDirectory() as td:
            td_path = Path(td)
            repo = td_path / "repo"
            scripts_dir = repo / "scripts"
            scripts_dir.mkdir(parents=True)
            for fname in ("fetch.py", "upgrade.py", "headroom.py", "run_3060.ps1"):
                shutil.copy2(ROOT / "scripts" / fname, scripts_dir / fname)

            work = td_path / "work"
            bin_dir = work / "bin-rc1"
            models_dir = work / "models"
            upgrades_dir = models_dir / "upgrades"
            bin_dir.mkdir(parents=True)
            upgrades_dir.mkdir(parents=True)

            # Build real tiny GGUF 160E -> 192E and real NCD1 delta patch
            m160 = models_dir / "NemoChonk-160E-Q3_K-Q4_K_M-v3.gguf"
            ref192 = td_path / "ref_192.gguf"
            m192 = models_dir / "NemoChonk-192E-Q3_K-Q4_K_M-v3.gguf"
            patch_file = upgrades_dir / "160-to-192-v3.ncd"
            make_tiny_gguf(m160, [1, 3])
            make_tiny_gguf(ref192, [0, 1, 2, 3])
            pack(m160, ref192, patch_file)

            sha160 = sha256_bytes(m160.read_bytes())
            sha192 = sha256_bytes(ref192.read_bytes())
            sha_patch = sha256_bytes(patch_file.read_bytes())
            (repo / "SHA256SUMS").write_text(
                f"{sha160}  NemoChonk-160E-Q3_K-Q4_K_M-v3.gguf\n"
                f"{sha192}  NemoChonk-192E-Q3_K-Q4_K_M-v3.gguf\n"
                f"{sha_patch}  upgrades/160-to-192-v3.ncd\n",
                encoding="utf-8",
            )

            # Create mock runtime files + valid archives in work dir (offline, no network)
            arg_log = td_path / "server_args.txt"
            mock_server_cmd = bin_dir / "llama-server.cmd"
            mock_server_cmd.write_text(
                "@echo off\r\n"
                'if "%1"=="--list-devices" (\r\n'
                "  echo CUDA0: Mock 12GB GPU\r\n"
                "  exit /b 0\r\n"
                ")\r\n"
                f'echo %* > "{arg_log}"\r\n'
                "exit /b %MOCK_SERVER_EXIT%\r\n",
                encoding="ascii",
            )
            mock_files = {
                "llama-server.exe": b"mock-server-placeholder",
                "llama-server-impl.dll": b"mock-impl",
                "llama-bench.exe": b"mock-bench",
                "llama-bench-impl.dll": b"mock-bench-impl",
                "llama-completion.exe": b"mock-completion",
                "llama-completion-impl.dll": b"mock-completion-impl",
                "llama.dll": b"mock-llama",
                "llama-common.dll": b"mock-common",
                "ggml.dll": b"mock-ggml",
                "ggml-base.dll": b"mock-base",
                "ggml-cpu.dll": b"mock-cpu",
                "mtmd.dll": b"mock-mtmd",
                "ggml-cuda.dll": b"mock-cuda",
                "cublas64_12.dll": b"mock-cublas",
                "cublasLt64_12.dll": b"mock-cublasLt",
                "cudart64_12.dll": b"mock-cudart",
            }
            for fname, content in mock_files.items():
                (bin_dir / fname).write_bytes(content)

            # Also pack valid mock zips so DLL integrity recovery can be tested offline
            rt_zip = work / "nemochonk-win-x64-avx2.zip"
            with zipfile.ZipFile(rt_zip, "w") as zf:
                for fname in list(mock_files)[:12]:
                    zf.writestr(fname, mock_files[fname])
            cuda_zip = work / "cuda.zip"
            with zipfile.ZipFile(cuda_zip, "w") as zf:
                zf.writestr("ggml-cuda.dll", mock_files["ggml-cuda.dll"])
            cudart_zip = work / "cudart.zip"
            with zipfile.ZipFile(cudart_zip, "w") as zf:
                for fname in ("cublas64_12.dll", "cublasLt64_12.dll", "cudart64_12.dll"):
                    zf.writestr(fname, mock_files[fname])

            # Copy real start.ps1 and substitute ONLY the mock archive/file hashes & .cmd shim
            ps1_text = (ROOT / "start.ps1").read_text(encoding="utf-8")
            ps1_text = re.sub(
                r"\$runtimeHash\s*=\s*'[0-9a-fA-F]{64}'",
                f"$runtimeHash = '{sha256_bytes(rt_zip.read_bytes())}'",
                ps1_text,
            )
            ps1_text = ps1_text.replace(
                "'e40bfae9707afcbc0fb2568e51aa475be055bee84f2c80c09da86b1fc11c59a5'",
                f"'{sha256_bytes(cuda_zip.read_bytes())}'",
            )
            ps1_text = ps1_text.replace(
                "'8c79a9b226de4b3cacfd1f83d24f962d0773be79f1e7b75c6af4ded7e32ae1d6'",
                f"'{sha256_bytes(cudart_zip.read_bytes())}'",
            )
            for fname, content in mock_files.items():
                ps1_text = re.sub(
                    rf"'{re.escape(fname)}'\s*=\s*'[0-9a-fA-F]{{64}}'",
                    f"'{fname}' = '{sha256_bytes(content).upper()}'",
                    ps1_text,
                )
            ps1_text = ps1_text.replace(
                "$server = Join-Path $bin 'llama-server.exe'",
                "$server = Join-Path $bin 'llama-server.cmd'",
            )
            test_start = repo / "start.ps1"
            test_start.write_text(ps1_text, encoding="utf-8")

            env = {"NEMOCHONK_PYTHON": sys.executable, "MOCK_SERVER_EXIT": "0"}

            # 1. FIRST LAUNCH of 192E offline: verifies 160E + patch, reconstructs 192E, verifies 192E, launches
            self.assertFalse(m192.exists())
            r1 = self._run_ps(test_start, ["-WorkDir", str(work), "-Variant", "192E"], env=env)
            self.assertEqual(r1.returncode, 0, r1.stderr + r1.stdout)
            self.assertIn("192E | context 2048 | --n-cpu-moe 20", r1.stdout)
            self.assertTrue(m192.exists())
            self.assertEqual(m192.read_bytes(), ref192.read_bytes())
            cmd1 = arg_log.read_text(encoding="utf-8")
            self.assertIn("--host 127.0.0.1", cmd1)
            self.assertIn("--n-cpu-moe 20", cmd1)

            # 2. SECOND LAUNCH of 192E offline (with -Context 8192): skips patch, verifies 192E offline, bumps cpu-moe 22 + q8_0 KV!
            arg_log.unlink()
            r2 = self._run_ps(
                test_start,
                ["-WorkDir", str(work), "-Variant", "192E", "-Context", "8192"],
                env=env,
            )
            self.assertEqual(r2.returncode, 0, r2.stderr + r2.stdout)
            self.assertIn("192E | context 8192 | --n-cpu-moe 22", r2.stdout)
            cmd2 = arg_log.read_text(encoding="utf-8")
            self.assertIn("--n-cpu-moe 22", cmd2)
            self.assertIn("--cache-type-k q8_0", cmd2)
            self.assertIn("--cache-type-v q8_0", cmd2)

            # 3. Non-zero server exit code propagates through start.ps1
            r_exit = self._run_ps(
                test_start,
                ["-WorkDir", str(work), "-Variant", "192E"],
                env={"NEMOCHONK_PYTHON": sys.executable, "MOCK_SERVER_EXIT": "42"},
            )
            self.assertEqual(r_exit.returncode, 42)

            # 4. Corrupted 192E on second launch fails cleanly without launching server
            arg_log.unlink()
            m192.write_bytes(b"corrupted-192e")
            r_bad192 = self._run_ps(
                test_start, ["-WorkDir", str(work), "-Variant", "192E"], env=env
            )
            self.assertNotEqual(r_bad192.returncode, 0)
            self.assertFalse(arg_log.exists())

            # 5. Corrupted 160E on first launch fails before patching
            m192.unlink()
            orig_160 = m160.read_bytes()
            m160.write_bytes(orig_160[:-1] + bytes([orig_160[-1] ^ 0xFF]))
            r_bad160 = self._run_ps(
                test_start, ["-WorkDir", str(work), "-Variant", "192E"], env=env
            )
            self.assertNotEqual(r_bad160.returncode, 0)
            self.assertFalse(m192.exists())

            # 6. Corrupted .ncd patch on first launch fails before reconstruction
            m160.write_bytes(orig_160)
            patch_file.write_bytes(patch_file.read_bytes() + b"tampered")
            r_badpatch = self._run_ps(
                test_start, ["-WorkDir", str(work), "-Variant", "192E"], env=env
            )
            self.assertNotEqual(r_badpatch.returncode, 0)
            self.assertFalse(m192.exists())

            # 7. Tampered ggml-cuda.dll is automatically recovered from verified cuda.zip
            (bin_dir / "ggml-cuda.dll").write_bytes(b"tampered-cuda-dll")
            r_recover = self._run_ps(test_start, ["-WorkDir", str(work), "-RuntimeOnly"], env=env)
            self.assertEqual(r_recover.returncode, 0, r_recover.stderr + r_recover.stdout)
            self.assertEqual((bin_dir / "ggml-cuda.dll").read_bytes(), mock_files["ggml-cuda.dll"])

            # 8. Tampered llama-bench.exe is automatically recovered from verified runtime zip
            (bin_dir / "llama-bench.exe").write_bytes(b"tampered-bench-exe")
            r_bench_rec = self._run_ps(test_start, ["-WorkDir", str(work), "-RuntimeOnly"], env=env)
            self.assertEqual(r_bench_rec.returncode, 0, r_bench_rec.stderr + r_bench_rec.stdout)
            self.assertEqual(
                (bin_dir / "llama-bench.exe").read_bytes(), mock_files["llama-bench.exe"]
            )


@unittest.skipUnless(find_bash(), "Requires bash")
class LinuxLauncherTests(unittest.TestCase):
    def setUp(self):
        self.bash = find_bash()
        self.script = ROOT / "scripts" / "serve_12gb.sh"

    def _to_bash_path(self, path: Path) -> str:
        s = str(path.resolve())
        if platform.system() == "Windows" and len(s) >= 2 and s[1] == ":":
            return f"/{s[0].lower()}{s[2:].replace(chr(92), '/')}"
        return s

    def _run_sh(self, args: list[str], env: dict[str, str]):
        merged_env = os.environ.copy()
        merged_env.update(env)
        return subprocess.run(
            [self.bash, self._to_bash_path(self.script), *args],
            capture_output=True,
            text=True,
            env=merged_env,
            check=False,
        )

    def test_bash_syntax_is_valid(self):
        res = subprocess.run(
            [self.bash, "-n", self._to_bash_path(self.script)],
            capture_output=True,
            text=True,
            check=False,
        )
        self.assertEqual(res.returncode, 0, res.stderr)

    def test_verifies_released_160e_and_reconstructed_192e_and_rejects_corruption(self):
        with tempfile.TemporaryDirectory() as td:
            td_path = Path(td)
            m160 = td_path / "NemoChonk-160E-Q3_K-Q4_K_M-v3.gguf"
            m192 = td_path / "NemoChonk-192E-Q3_K-Q4_K_M-v3.gguf"
            custom = td_path / "my-custom-local.gguf"
            m160.write_bytes(b"mock-linux-160e")
            m192.write_bytes(b"mock-linux-192e")
            custom.write_bytes(b"mock-custom-model")

            manifest = td_path / "SHA256SUMS"
            manifest.write_text(
                f"{sha256_bytes(m160.read_bytes())}  {m160.name}\n"
                f"{sha256_bytes(m192.read_bytes())}  {m192.name}\n",
                encoding="utf-8",
            )

            mock_server = td_path / "mock-llama-server.sh"
            mock_server.write_text(
                '#!/usr/bin/env bash\necho "ARGS: $*"\n', encoding="utf-8", newline="\n"
            )
            mock_server.chmod(0o755)

            base_env = {
                "LLAMA_SERVER": self._to_bash_path(mock_server),
                "MANIFEST": self._to_bash_path(manifest),
            }

            # 1. Verified 160E launches on loopback with --n-cpu-moe 16
            r160 = self._run_sh([self._to_bash_path(m160)], base_env)
            self.assertEqual(r160.returncode, 0, r160.stderr + r160.stdout)
            self.assertIn("--host 127.0.0.1", r160.stdout)
            self.assertIn("--n-cpu-moe 16", r160.stdout)

            # 2. Verified reconstructed 192E at 8K context auto-bumps to --n-cpu-moe 22 + q8_0 KV
            r192 = self._run_sh(
                [self._to_bash_path(m192)],
                {**base_env, "CONTEXT": "8192", "PORT": "8085"},
            )
            self.assertEqual(r192.returncode, 0, r192.stderr + r192.stdout)
            self.assertIn("--n-cpu-moe 22", r192.stdout)
            self.assertIn("--cache-type-k q8_0", r192.stdout)
            self.assertIn("--cache-type-v q8_0", r192.stdout)
            self.assertIn("--port 8085", r192.stdout)

            # 3. Corrupted released 192E ALWAYS fails (even if ALLOW_UNVERIFIED=1!)
            m192.write_bytes(b"corrupted-192e")
            r_corrupt = self._run_sh(
                [self._to_bash_path(m192)],
                {**base_env, "ALLOW_UNVERIFIED": "1"},
            )
            self.assertNotEqual(r_corrupt.returncode, 0)
            self.assertIn("SHA-256 mismatch", r_corrupt.stderr)

            # 4. Custom/local unmanifested build fails closed by default
            r_custom_fail = self._run_sh([self._to_bash_path(custom)], base_env)
            self.assertNotEqual(r_custom_fail.returncode, 0)
            self.assertIn("ALLOW_UNVERIFIED=1", r_custom_fail.stderr)

            # 5. Custom/local build succeeds with explicit ALLOW_UNVERIFIED=1
            r_custom_ok = self._run_sh(
                [self._to_bash_path(custom)],
                {**base_env, "ALLOW_UNVERIFIED": "1"},
            )
            self.assertEqual(r_custom_ok.returncode, 0, r_custom_ok.stderr + r_custom_ok.stdout)
            self.assertIn("WARNING:", r_custom_ok.stderr)
            self.assertIn("--host 127.0.0.1", r_custom_ok.stdout)

            # 6. Invalid env arguments rejected
            for bad_env in (
                {"PORT": "99999"},
                {"CONTEXT": "128"},
                {"CPU_MOE": "99"},
                {"CACHE_TYPE_K": "invalid"},
                {"THREADS": "0"},
            ):
                r_bad = self._run_sh([self._to_bash_path(m160)], {**base_env, **bad_env})
                self.assertNotEqual(r_bad.returncode, 0, f"Expected failure for {bad_env}")

            with manifest.open("a", encoding="utf-8") as stream:
                stream.write(f"{'a' * 64}  {m160.name}\n")
            conflict = self._run_sh(
                [self._to_bash_path(m160)], {**base_env, "ALLOW_UNVERIFIED": "1"}
            )
            self.assertNotEqual(conflict.returncode, 0)
            self.assertIn("Conflicting", conflict.stderr)
            self.assertNotIn("ARGS:", conflict.stdout)


if __name__ == "__main__":
    unittest.main()
