"""Repository-integrity regression tests for links, figure inputs, launcher manifests, and probe disjointness."""

import re
import subprocess
import sys
import unittest
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "scripts"))


def tracked_files() -> set[Path]:
    out = subprocess.check_output(["git", "ls-files"], cwd=ROOT, text=True)
    return {(ROOT / line.strip()).resolve() for line in out.splitlines() if line.strip()}


class RepoIntegrityTests(unittest.TestCase):
    def test_markdown_relative_links_exist_and_are_tracked(self):
        tracked = tracked_files()
        md_files = [ROOT / "README.md", *sorted((ROOT / "docs").glob("*.md"))]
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


if __name__ == "__main__":
    unittest.main()
