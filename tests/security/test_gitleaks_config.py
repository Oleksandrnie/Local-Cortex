from pathlib import Path
import shutil
import subprocess
import tempfile
import unittest

ROOT = Path(__file__).resolve().parents[2]
REVIEWED = "bd75c21a6163bfa3c49dd6ec605c39c2428c7d5e"
OTHER = "0123456789abcdef0123456789abcdef01234567"


@unittest.skipUnless(shutil.which("gitleaks"), "requires installed Gitleaks")
class GitleaksConfigTests(unittest.TestCase):
    def scan(self, filename, content):
        with tempfile.TemporaryDirectory(prefix="synthetic-leak-rule-") as name:
            root = Path(name)
            (root / filename).write_text(content)
            for args in (
                ["init", "-b", "fixture"],
                ["add", "--", filename],
                [
                    "-c",
                    "user.name=Synthetic Fixture",
                    "-c",
                    "user.email=fixture@example.invalid",
                    "commit",
                    "-m",
                    "Synthetic scanner fixture",
                ],
            ):
                subprocess.run(["git", *args], cwd=root, capture_output=True, check=True)
            result = subprocess.run(
                [
                    "gitleaks",
                    "git",
                    ".",
                    "--log-opts=HEAD",
                    "--config",
                    str(ROOT / ".gitleaks.toml"),
                    "--redact",
                    "--no-banner",
                ],
                cwd=root,
                capture_output=True,
                text=True,
                timeout=30,
            )
            return result.returncode, result.stderr

    def test_exact_reviewed_metadata_is_allowed(self):
        for value in (REVIEWED, "428c66f9c0635d3ac8ee553cf279715faeae0653"):
            with self.subTest(value=value):
                code, output = self.scan(".secrets.baseline", f'  "hashed_secret": "{value}",\n')
                self.assertEqual(code, 0, output)

    def test_new_hash_same_file_is_not_excluded(self):
        code, output = self.scan(".secrets.baseline", f'  "hashed_secret": "{OTHER}",\n')
        self.assertEqual(code, 1, output)

    def test_reviewed_hash_in_other_file_is_not_excluded(self):
        code, output = self.scan("fixture.txt", f'  "hashed_secret": "{REVIEWED}",\n')
        self.assertEqual(code, 1, output)

    def test_other_field_same_file_is_not_excluded(self):
        code, output = self.scan(".secrets.baseline", f'  "api_key": "{REVIEWED}",\n')
        self.assertEqual(code, 1, output)
