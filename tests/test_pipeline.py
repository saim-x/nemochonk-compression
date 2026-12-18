import json
import sys
import tempfile
import unittest
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts"))
from arc_eval import run_arc
from audit import inspect_shard
from calibration import corpus
from capabilities import matches_call, matches_literal
from compare import read_metrics
from evaluate import correct
from prune import chunk_count, matrix, remap, select, write_subset
from quant import weights
from summary import paired_arc


class AuditTests(unittest.TestCase):
    def test_reference_pairing(self):
        common = {"revision": "pinned", "protocol": "greedy", "split": "test"}
        correct = {"id": "a", "pass": True, "expected": "B", "predicted": "B"}
        wrong = {**correct, "pass": False, "predicted": "D"}
        runs = {
            "reference": {**common, "rows": [correct]},
            "candidate": {**common, "rows": [wrong, {**correct, "id": "b"}]},
        }
        report = paired_arc(runs)["candidate"]
        self.assertEqual((report["lost"], report["common"]["n"], report["all"]["n"]), (1, 1, 2))
        runs["candidate"]["rows"].reverse()
        with self.assertRaises(ValueError):
            paired_arc(runs)

    def test_literal_grading(self):
        self.assertTrue(matches_literal(" [1, 'a'] ", '[1, "a"]'))
        self.assertFalse(matches_literal("True", "1"))
        self.assertFalse(matches_literal("list(range(3))", "[0, 1, 2]"))
        self.assertFalse(matches_literal("3 followed by text", "3"))

    def test_function_calls(self):
        params = {"sku": "005", "store": 1}
        call = {"function": {"name": "stock", "arguments": json.dumps(params)}}
        self.assertTrue(matches_call([call], "stock", params))
        self.assertFalse(matches_call([call], "other", params))
        self.assertFalse(matches_call([call, call], "stock", params))
        call["function"]["arguments"] = '{"sku":"005","store":true}'
        self.assertFalse(matches_call([call], "stock", params))

    def test_arc_grader(self):
        from unittest.mock import patch

        responses = iter([" ", "A", " B"])
        with patch("arc_eval.cases", return_value=[("1", "q", "A"), ("2", "q", "A")]):
            run = run_arc(lambda *_: {"content": next(responses)}, 2)
        self.assertEqual((run["correct"], run["n"]), (1, 2))

    def test_arc_resume(self):
        from unittest.mock import Mock, patch

        with tempfile.TemporaryDirectory() as td:
            path = Path(td) / "run.partial"
            with patch("arc_eval.cases", return_value=[("1", "q", "A")]):
                run_arc(lambda *_: {"content": " A"}, 1, checkpoint=path)
            post = Mock(return_value={"content": " B"})
            with patch("arc_eval.cases", return_value=[("1", "q", "A"), ("2", "q", "B")]):
                r = run_arc(post, 2, checkpoint=path, resume=True)
                self.assertEqual(r["correct"], 2)
                post.assert_called_once()
            with patch("arc_eval.cases", return_value=[("other", "q", "A"), ("2", "q", "B")]):
                with self.assertRaises(ValueError):
                    run_arc(post, 2, checkpoint=path, resume=True)

    def test_unfinished_log(self):
        with self.assertRaises(ValueError):
            read_metrics("Mean PPL(Q) : 2.1 ± 1.1")

    def test_log_parser(self):
        sample = "\n".join(
            f"{field} : 1.250 ± 0.010"
            for field in [
                "Mean PPL(Q)",
                "Mean PPL(base)",
                "Mean PPL(Q)/PPL(base)",
                "Mean    KLD",
                "Same top p",
            ]
        )
        self.assertEqual(read_metrics(sample)["kl_nats"], {"value": 1.25, "se": 0.01})

    def test_header(self):
        h = json.dumps({"a": {"data_offsets": [0, 4]}}).encode()
        self.assertIn("a", inspect_shard(h, len(h) + 12))
        with self.assertRaises(ValueError):
            inspect_shard(h, len(h) + 13)

    def test_calibration(self):
        self.assertEqual(list(corpus()), list(corpus()))
        self.assertEqual(len(list(corpus())), 44)


class SelectionTests(unittest.TestCase):
    def test_chunk_count(self):
        rows = {"a": {"assignments": 15360}, "b": {"assignments": 15360}}
        self.assertEqual(chunk_count(rows, 512), 3)
        rows["a"]["assignments"] = 999
        with self.assertRaises(ValueError):
            chunk_count(rows, 512)

    def test_ggml_padded_axes(self):
        self.assertEqual(matrix(np.zeros((1, 1, 512, 1))).shape, (512, 1))
        self.assertEqual(matrix(np.zeros((1, 1, 512, 768))).shape, (512, 768))
        with self.assertRaises(ValueError):
            matrix(np.zeros((2, 1, 512, 1)))

    def test_imatrix_mapping(self):
        lookup = {"blk.4.": {"ids": [6, 10]}}
        for suffix in ("counts", "in_sum", "in_sum2"):
            name = "blk.4.ffn_down_exps.weight." + suffix
            self.assertEqual(remap(name, (512, 1), lookup, True), [6, 10])
        self.assertIsNone(remap("blk.4.ffn_gate_inp.weight.in_sum2", (1, 3072), lookup, True))

    def test_strict_grading(self):
        self.assertTrue(correct("  Tokyo. ", "Tokyo"))
        self.assertFalse(correct("It could be Tokyo", "Tokyo"))
        self.assertFalse(correct('{"ok": 1}', {"ok": True}))
        self.assertTrue(correct('{"ok":true}', {"ok": True}))
        self.assertFalse(correct('{"ok":true,"details":1}', {"ok": True}))

    def test_ties_and_order(self):
        ids = select([1, 4, 4, 6], [1, 4, 4, 6], 2)
        np.testing.assert_array_equal(ids, [1, 3])

    def test_bad_profile(self):
        for counts in ([0, 0], [-2, 10], [2, np.nan]):
            with self.assertRaises(ValueError):
                select(counts, [1, 2], 1)

    def test_frequency_and_energy_differ(self):
        self.assertEqual(select([10, 9], [1, 1000], 1).item(), 1)
        self.assertEqual(select([10, 9], [1, 1000], 1, "frequency").item(), 0)

    def test_shrinkage(self):
        w = weights(np.array([[0, 0], [0, 100]]), np.array([0, 2]))
        np.testing.assert_allclose(w.mean(axis=1), 1)
        self.assertTrue(np.all(w > 0))

    def test_bad_axis(self):
        with self.assertRaises(ValueError):
            remap("blk.0.ffn_up_exps.weight", (256, 512), {"blk.0.": {"ids": [7]}}, False)

    def test_padded_round_trip(self):
        self.test_round_trip(padded=True)

    def test_round_trip(self, padded=False):
        import gguf

        with tempfile.TemporaryDirectory() as td:
            src, dst = (Path(td) / f"{s}.gguf" for s in ("in", "out"))
            w = gguf.GGUFWriter(src, "nemochonk")
            w.add_uint32("nemochonk.expert_count", 512)
            w.add_uint32("nemochonk.expert_used_count", 10)
            w.add_array("test.tags", ["x", "y"])
            arrays = {}
            for name, shape in [
                ("ffn_up_exps.weight", (512, 3, 4)),
                ("ffn_down_exps.weight", (512, 4, 3)),
                ("ffn_gate_inp.weight", (512, 4)),
                ("exp_probs_b.bias", (512,)),
                ("ffn_up_shexp.weight", (512, 4)),
            ]:
                value = np.arange(np.prod(shape), dtype=np.float32).reshape(shape)
                arrays["blk.3." + name] = value
                if padded and "shexp" not in name:
                    value = value.reshape((1,) * (4 - value.ndim) + value.shape)
                w.add_tensor("blk.3." + name, value)
            w.write_header_to_file()
            w.write_kv_data_to_file()
            w.write_tensors_to_file()
            w.close()
            ids = list(range(5, 65, 5))
            write_subset(gguf.GGUFReader(src), dst, {"blk.3.": {"ids": ids}}, len(ids))
            rd = gguf.GGUFReader(dst)
            self.assertEqual(rd.fields["nemochonk.expert_count"].contents(), len(ids))
            self.assertEqual(rd.fields["nemochonk.expert_used_count"].contents(), 10)
            self.assertEqual(rd.fields["test.tags"].contents(), ["x", "y"])
            for t in rd.tensors:
                expected = arrays[t.name]
                if "shexp" not in t.name:
                    expected = expected[ids]
                np.testing.assert_array_equal(t.data, expected)
            del t, rd

    def test_multistage_subset_round_trip(self):
        import gguf

        with tempfile.TemporaryDirectory() as td:
            src, dst = (Path(td) / f"{s}.gguf" for s in ("in224", "out160"))
            w = gguf.GGUFWriter(src, "nemochonk")
            w.add_uint32("nemochonk.expert_count", 224)
            w.add_uint32("nemochonk.expert_used_count", 10)
            arrays = {}
            for name, shape in [
                ("ffn_up_exps.weight", (224, 2, 3)),
                ("ffn_down_exps.weight", (224, 3, 2)),
                ("ffn_gate_inp.weight", (224, 3)),
                ("exp_probs_b.bias", (224,)),
            ]:
                value = np.arange(np.prod(shape), dtype=np.float32).reshape(shape)
                arrays["blk.3." + name] = value
                w.add_tensor("blk.3." + name, value)
            w.write_header_to_file()
            w.write_kv_data_to_file()
            w.write_tensors_to_file()
            w.close()
            ids = list(range(0, 160))
            write_subset(
                gguf.GGUFReader(src), dst, {"blk.3.": {"ids": ids}}, len(ids), source_experts=224
            )
            rd = gguf.GGUFReader(dst)
            self.assertEqual(rd.fields["nemochonk.expert_count"].contents(), 160)
            for t in rd.tensors:
                np.testing.assert_array_equal(t.data, arrays[t.name][ids])
            del t, rd

    def test_headroom_v3_estimates(self):
        from headroom import estimate

        with tempfile.TemporaryDirectory() as td:
            p = Path(td) / "NemoChonk-160E-Q3_K-Q4_K_M-v3.gguf"
            p.write_bytes(b"\0")
            # Stub file size check via monkeypatch of stat is overkill; verify non-None tuple shape
            ram, vram = estimate(p, 19)
            self.assertGreaterEqual(ram, 4608)
            self.assertIsInstance(vram, int)
