"""Tests for the memory estimates and evaluation controls. No weights or network required."""

import hashlib
import json
import math
import re
import sys
import tempfile
import unittest
from pathlib import Path
from unittest.mock import Mock, patch

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "scripts"))

import arc_eval  # noqa: E402
import headroom  # noqa: E402
from context_probe import run_probe  # noqa: E402
from evaluate import checkpoint_identity  # noqa: E402


class MemoryChecks(unittest.TestCase):
    def test_estimates_use_the_recorded_buffers(self):
        for variant, cutoff, file in [
            ("160E", 16, "v3/rtx3060-160e-q3k-v3-cpu16-full.json"),
            ("160E", 18, "v3/rtx3060-160e-q3k-v3.json"),
            ("192E", 20, "v3/rtx3060-192e-q3k-v3.json"),
            ("192E", 22, "v3/rtx3060-192e-cpu22-ctx8192-q8kv.json"),
            ("224E", 26, "hybrid/extended224hi.json"),
        ]:
            run = json.loads((ROOT / "results" / file).read_text(encoding="utf8"))
            self.assertEqual(headroom.LAYOUTS[variant][0], run["model"])
            buffers = dict(
                re.findall(
                    r"(CUDA_Host|CUDA0) model buffer size =\s*([\d.]+)", "\n".join(run["placement"])
                )
            )
            expected = (
                math.ceil(float(buffers["CUDA_Host"]) + 1792),
                math.ceil(float(buffers["CUDA0"]) + 1024),
            )
            self.assertEqual(headroom.estimate(Path(run["model"]), cutoff), expected, variant)

    def test_insufficient_and_unknown_memory_and_8k_cutoff(self):
        with patch.object(headroom, "available", return_value=(5000, 8500)):
            self.assertEqual(headroom.check("160E", 2048), 1)
        with patch.object(headroom, "available", return_value=(16000, None)):
            self.assertEqual(headroom.check("192E", 8192), 2)
        with patch.object(headroom, "available", return_value=(10000, 10300)):
            self.assertEqual(headroom.check("192E", 8192), 0)
            self.assertEqual(headroom.check("192E", 8192, 20), 1)


class ContextChecks(unittest.TestCase):
    def server(self, endpoint, payload):
        if endpoint == "/tokenize":
            return {"tokens": list(payload["content"].encode())}
        self.assertEqual(endpoint, "/completion")
        self.assertFalse(payload["cache_prompt"])
        prompt = bytes(payload["prompt"]).decode()
        parcel = re.search(r"code for parcel (\d+)", prompt).group(1)
        codes = re.findall(rf"Parcel {parcel} has code (\d+)\.", prompt)
        self.assertEqual(len(codes), 1)
        return {
            "content": codes[0],
            "stop_type": "word",
            "truncated": False,
            "tokens_evaluated": len(prompt),
            "timings": {"prompt_n": len(prompt), "predicted_n": 4},
        }

    def test_depths_fill_and_replay(self):
        probe = run_probe(self.server, 8192)
        self.assertEqual((probe["correct"], probe["prompt_tokens"]), (3, 7782))
        replay = run_probe(self.server, 8192)
        for row, repeated, depth in zip(probe["rows"], replay["rows"], (10, 50, 90), strict=True):
            self.assertEqual(row["prompt_sha256"], repeated["prompt_sha256"])
            self.assertAlmostEqual(row["record_token_offset"] / 7782, depth / 100, delta=0.005)

    def test_cached_or_truncated_rejected_and_limit_not_scored(self):
        def post(endpoint, payload):
            result = self.server(endpoint, payload)
            if endpoint == "/completion":
                result.update(overrides)
            return result

        for overrides in [
            {"truncated": True},
            {"tokens_evaluated": 170},
            {"timings": {"prompt_n": 170, "predicted_n": 4}},
        ]:
            with self.assertRaisesRegex(ValueError, "context probe"):
                run_probe(post, 4096)
        overrides = {"stop_type": "limit"}
        self.assertEqual(run_probe(post, 4096)["correct"], 0)


class ArcChecks(unittest.TestCase):
    def test_reject_truncated_prompts_even_when_answer_is_valid(self):
        for sequence in [
            [{"content": " A", "truncated": True}],
            [{"content": " "}, {"content": "A", "truncated": True}],
        ]:
            with self.assertRaisesRegex(ValueError, "Truncated choice"):
                arc_eval.grade_choices(Mock(side_effect=sequence), [("1", "prompt", "A")], "ARC")

    def test_fixed_followup_and_overlap_audit(self):
        rows = [
            {"id": str(i), "question": f"item {i}", "choices": {"label": list("ABCD")}}
            for i in range(500)
        ]
        expected = sorted(
            rows[250:],
            key=lambda r: hashlib.sha256(("nemochonk/arc-followup/" + r["id"]).encode()).digest(),
        )
        digest = hashlib.sha256("\n".join(r["id"] for r in expected).encode()).hexdigest()
        with self.assertRaisesRegex(ValueError, "selection changed"):
            arc_eval.followup_rows(rows)
        with patch.object(arc_eval, "FOLLOWUP_IDS", digest):
            self.assertEqual(arc_eval.followup_rows(rows), expected)
            training = [{"id": "new", "question": "ITEM   255"}]
            with patch.object(arc_eval, "load_rows", side_effect=[rows, training]):
                with self.assertRaisesRegex(ValueError, "repeated question"):
                    arc_eval.audit_followup(None)

    def test_resume_bound_to_model_protocol_and_flags_except_port(self):
        with tempfile.TemporaryDirectory() as td:
            checkpoint = Path(td) / "run.partial"
            model = Path(td) / "model.gguf"
            model.write_bytes(b"first")

            def key(port="9876", context="2048", followup=False):
                return checkpoint_identity(
                    model, Path(sys.executable), ["--port", port, "-c", context], followup
                )

            original = key()
            self.assertEqual(original, key(port="1234"))
            self.assertNotEqual(original, key(context="4096"))
            self.assertNotEqual(original, key(followup=True))
            model.write_bytes(b"another model")
            with patch.object(arc_eval, "cases", return_value=[("one", "question", "B")]):
                arc_eval.run_arc(
                    lambda *_: {"content": " A"}, 1, checkpoint=checkpoint, identity=original
                )
                post = Mock()
                with self.assertRaisesRegex(ValueError, "Different model"):
                    arc_eval.run_arc(post, 1, checkpoint=checkpoint, resume=True, identity=key())
                post.assert_not_called()
            checkpoint.write_text("[]")
            with self.assertRaisesRegex(ValueError, "legacy"):
                arc_eval.read_checkpoint(checkpoint, original)
