"""Repository-integrity regression tests for links, figure inputs, launcher manifests, and probe disjointness."""

import json
import re
import subprocess
import sys
import unittest
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "scripts"))


def tracked_files() -> set[Path]:
    if not (ROOT / ".git").exists():
        # A source archive has no Git index. Check its own files, even inside another checkout.
        return {p.resolve() for p in ROOT.rglob("*") if p.is_file()}
    out = subprocess.check_output(["git", "ls-files"], cwd=ROOT, text=True)
    return {(ROOT / line.strip()).resolve() for line in out.splitlines() if line.strip()}


class RepoIntegrityTests(unittest.TestCase):
    def test_project_attribution(self):
        for name in ("LICENSE", "NOTICE", "CITATION.cff"):
            text = (ROOT / name).read_text(encoding="utf-8")
            self.assertIn("Saim", text, name)
            self.assertIn("Muhammad", text, name)

    def test_apache_license_has_canonical_grants_and_disclaimers(self):
        text = (ROOT / "LICENSE").read_text(encoding="utf-8")
        for clause in (
            "2. Grant of Copyright License.",
            "3. Grant of Patent License.",
            "no-charge, royalty-free, irrevocable",
            "MERCHANTABILITY, or FITNESS FOR A",
            "9. Accepting Warranty or Additional Liability.",
            "Copyright 2026 Muhammad Saim",
        ):
            self.assertIn(clause, text)

    def test_markdown_relative_links_exist_and_are_tracked(self):
        tracked = tracked_files()
        md_files = [ROOT / "README.md", ROOT / "SECURITY.md", *sorted((ROOT / "docs").glob("*.md"))]
        link_re = re.compile(r"!?\[[^\]]*\]\(([^)]+)\)")
        for md in md_files:
            text = md.read_text(encoding="utf-8")
            for raw in link_re.findall(text):
                target = raw.split("#", 1)[0].strip()
                if not target or target.startswith(("http://", "https://", "mailto:")):
                    continue
                resolved = (md.parent / target).resolve()
                self.assertTrue(
                    resolved.exists(),
                    f"Broken relative link in {md.relative_to(ROOT)}: {raw}",
                )
                if resolved.is_file():
                    self.assertIn(
                        resolved,
                        tracked,
                        f"Relative link in {md.relative_to(ROOT)} points to untracked file: {raw}",
                    )

    def test_make_figures_inputs_exist_and_are_tracked(self):
        tracked = tracked_files()
        src = (ROOT / "scripts" / "make_figures.py").read_text(encoding="utf-8")
        refs = re.findall(r'ROOT\s*/\s*["\']([^"\']+)["\']', src)
        self.assertGreater(len(refs), 10, "Expected figure data paths in make_figures.py")
        for rel in refs:
            resolved = (ROOT / rel).resolve()
            self.assertTrue(resolved.exists(), f"Missing make_figures.py input: {rel}")
            if resolved.is_file():
                self.assertIn(resolved, tracked, f"Untracked make_figures.py input: {rel}")

    def test_start_ps1_variants_match_sha256sums(self):
        sums_text = (ROOT / "SHA256SUMS").read_text(encoding="utf-8").splitlines()
        self.assertGreater(len(sums_text), 0)
        manifest = {}
        for line in sums_text:
            parts = line.split("  ", 1)
            self.assertEqual(len(parts), 2, f"Malformed SHA256SUMS line: {line!r}")
            digest, name = parts
            self.assertRegex(digest, r"^[0-9a-f]{64}$", f"Invalid SHA-256 for {name}")
            manifest[name] = digest

        ps1 = (ROOT / "start.ps1").read_text(encoding="utf-8")
        files = re.findall(r"File\s*=\s*'([^']+)'", ps1)
        self.assertGreaterEqual(len(files), 2)
        for fname in files:
            self.assertIn(fname, manifest, f"start.ps1 variant {fname} missing from SHA256SUMS")
        # Also verify delta patch referenced by start.ps1 is in SHA256SUMS
        patches = re.findall(r"'(upgrades/[^']+\.ncd)'", ps1)
        for patch in patches:
            self.assertIn(patch, manifest, f"start.ps1 patch {patch} missing from SHA256SUMS")

    def test_unseen_tools_disjoint_from_calibration_and_tools8(self):
        import calibrate_v3
        import capabilities

        self.assertEqual(len(capabilities.UNSEEN_CASES), 24)
        base_names = {t["function"]["name"] for t in capabilities.TOOLS}
        unseen_names = {t["function"]["name"] for t in capabilities.UNSEEN_TOOLS}
        self.assertEqual(base_names & unseen_names, set())
        cal_text = "\n".join(t[0] for t in calibrate_v3.EXTRA_TOOLS)
        for name in unseen_names:
            self.assertNotIn(name, cal_text, f"Unseen tool {name} overlaps calibrate_v3.py")

    def test_selection_plans_use_the_same_parent_and_nested_experts(self):
        plans = [
            json.loads((ROOT / "results/v3" / f"selection-{n}-v3.json").read_text())
            for n in (160, 192)
        ]
        parent = json.loads((ROOT / "results/hybrid/selection-224-hybrid.json").read_text())
        self.assertEqual(len(parent["layers"]), 28)
        for plan, keep in zip(plans, (160, 192), strict=True):
            self.assertEqual((plan["source_experts"], plan["keep"]), (224, keep))
            self.assertEqual(plan["layers"].keys(), parent["layers"].keys())
            for layer, row in plan["layers"].items():
                self.assertEqual(row["assignments"], 16 * 512 * 10)
                self.assertEqual(parent["layers"][layer]["assignments"], 15 * 512 * 10)
                self.assertEqual(row["ids"], sorted(set(row["ids"])))
                self.assertEqual(len(row["ids"]), keep)
                self.assertTrue(0 <= min(row["ids"]) <= max(row["ids"]) < 224)
        for layer, small in plans[0]["layers"].items():
            self.assertLess(set(small["ids"]), set(plans[1]["layers"][layer]["ids"]))

    def test_summary_detects_bad_evidence(self):
        from release_summary import grade, timing

        bad = {"id": "example", "expected": "A", "predicted": "B", "pass": True}
        with self.assertRaises(ValueError):
            grade({"arc": {"correct": 1, "n": 1, "rows": [bad]}}, "arc", 1)
        with self.assertRaises(ValueError):
            timing({"model": "example", "trials": []})

    def test_mixed_evaluation_options_cannot_silently_drop_probes(self):
        from types import SimpleNamespace

        from evaluate import run

        args = SimpleNamespace(suite=False, arc=50, breadth=False, crux=50)
        with self.assertRaisesRegex(ValueError, "--suite"):
            run(args)
        args.crux = 0
        args.tools = args.tools_unseen = args.resume_arc = False
        args.crux_max_tokens = 512
        with self.assertRaisesRegex(ValueError, "--crux"):
            run(args)


if __name__ == "__main__":
    unittest.main()
