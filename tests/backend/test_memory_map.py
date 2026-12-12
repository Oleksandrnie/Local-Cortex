"""Synthetic Memory Bank maps and temporary Git repositories only."""

import contextlib
import copy
import importlib.util
import io
import json
import subprocess
import tempfile
import unittest
from pathlib import Path


SCRIPT = Path(__file__).resolve().parents[2] / "scripts" / "check_memory_map.py"
SPEC = importlib.util.spec_from_file_location("check_memory_map", SCRIPT)
memory_map = importlib.util.module_from_spec(SPEC)
SPEC.loader.exec_module(memory_map)


class MemoryMapTests(unittest.TestCase):
    def setUp(self):
        self.temp = tempfile.TemporaryDirectory()
        self.addCleanup(self.temp.cleanup)
        self.root = Path(self.temp.name)
        self.route = {
            "id": "synthetic-feature",
            "task": "Find the synthetic feature",
            "entrypoints": ["src/feature.py"],
            "dependencies": ["src/helper.py"],
            "docs": ["docs/feature.md"],
            "tests": ["tests/test_feature.py"],
        }
        for field in memory_map.PATH_FIELDS:
            for path in self.route[field]:
                self.write(path, "synthetic fixture\n")
        self.write_map()

    def write(self, path, text):
        target = self.root / path
        target.parent.mkdir(parents=True, exist_ok=True)
        target.write_text(text, encoding="utf-8")

    def write_map(self, routes=None):
        self.write(memory_map.MAP_PATH, json.dumps({"routes": routes or [self.route]}))

    def git(self, *args):
        return subprocess.run(
            ["git", *args], cwd=self.root, capture_output=True, text=True, check=True
        ).stdout.strip()

    def init_git(self):
        self.git("init", "--initial-branch=main")
        self.git("config", "user.name", "Synthetic Test")
        self.git("config", "user.email", "synthetic@example.invalid")
        self.commit()
        return self.git("rev-parse", "HEAD")

    def commit(self):
        self.git("add", "--all")
        self.git("commit", "-m", "Synthetic fixture")

    def run_main(self, args):
        output, error = io.StringIO(), io.StringIO()
        with contextlib.redirect_stdout(output), contextlib.redirect_stderr(error):
            status = memory_map.main(args, root=self.root)
        return status, output.getvalue(), error.getvalue()

    def test_valid_map_and_cli(self):
        self.assertEqual(memory_map.load_map(self.root), {self.route["id"]: self.route})
        status, output, error = self.run_main([])
        self.assertEqual(status, 0)
        self.assertIn("Memory map valid (1 routes)", output)
        self.assertEqual(error, "")

    def test_invalid_structure(self):
        invalid = [None, [], {}, {"routes": {}}, {"routes": [None]}]
        for field, value in (("id", ""), ("task", " "), ("docs", "docs/feature.md")):
            route = {**self.route, field: value}
            invalid.append({"routes": [route]})
        missing = dict(self.route)
        del missing["tests"]
        invalid.extend(({"routes": [missing]}, {"routes": [self.route, self.route]}))
        for data in invalid:
            with self.subTest(data=data), self.assertRaises(memory_map.MemoryMapError):
                memory_map.validate_map(data, self.root)

    def test_unsafe_duplicate_missing_and_directory_paths(self):
        paths = [
            "../escape.py",
            "/absolute.py",
            "src/../feature.py",
            "./src/feature.py",
            "src//feature.py",
            "C:/feature.py",
            "src\\feature.py",
            "bad\nname.py",
            "missing.py",
            "src",
            10,
            None,
        ]
        for path in paths:
            route = {**self.route, "entrypoints": [path]}
            with self.subTest(path=path), self.assertRaises(memory_map.MemoryMapError):
                memory_map.validate_map({"routes": [route]}, self.root)
        route = {**self.route, "entrypoints": ["src/feature.py", "src/feature.py"]}
        with self.assertRaises(memory_map.MemoryMapError):
            memory_map.validate_map({"routes": [route]}, self.root)

    def test_symlink_cannot_escape_repository(self):
        with tempfile.TemporaryDirectory() as external:
            target = Path(external) / "fixture.py"
            target.write_text("synthetic\n", encoding="utf-8")
            (self.root / "escape.py").symlink_to(target)
            route = {**self.route, "entrypoints": ["escape.py"]}
            with self.assertRaises(memory_map.MemoryMapError):
                memory_map.validate_map({"routes": [route]}, self.root)
            (self.root / memory_map.MAP_PATH).unlink()
            (self.root / memory_map.MAP_PATH).symlink_to(target)
            with self.assertRaises(memory_map.MemoryMapError):
                memory_map.load_map(self.root)

    def test_runtime_paths_and_symlink_targets_are_rejected(self):
        for prefix in memory_map.RUNTIME_ROOTS:
            path = prefix + "/synthetic.txt"
            self.write(path, "synthetic runtime fixture\n")
            route = {**self.route, "docs": [path]}
            with self.subTest(path=path), self.assertRaises(memory_map.MemoryMapError):
                memory_map.validate_map({"routes": [route]}, self.root)
        (self.root / "linked.txt").symlink_to(self.root / "data/synthetic.txt")
        route = {**self.route, "docs": ["linked.txt"]}
        with self.assertRaises(memory_map.MemoryMapError):
            memory_map.validate_map({"routes": [route]}, self.root)
        (self.root / memory_map.MAP_PATH).unlink()
        (self.root / memory_map.MAP_PATH).symlink_to(self.root / "data/synthetic.txt")
        with self.assertRaises(memory_map.MemoryMapError):
            memory_map.load_map(self.root)

    def test_invalid_json_and_duplicate_keys(self):
        for content in ('{"routes":', '{"routes": [], "routes": []}'):
            self.write(memory_map.MAP_PATH, content)
            status, _, error = self.run_main([])
            self.assertEqual(status, 1)
            self.assertIn("valid JSON", error)

    def test_changes_include_commits_index_worktree_deletions_and_untracked(self):
        base = self.init_git()
        self.write("src/feature.py", "committed change\n")
        self.commit()
        self.git("mv", "src/helper.py", "src/renamed helper.py")
        (self.root / "docs/feature.md").unlink()
        self.write("tests/test_feature.py", "unstaged change\n")
        self.write("new file\nwith newline.py", "untracked\n")
        self.write(".gitignore", "ignored.py\n")
        self.write("ignored.py", "ignored\n")
        commit, paths = memory_map.changed_paths(self.root, base)
        self.assertEqual(commit, base)
        self.assertEqual(
            paths,
            {
                "src/feature.py",
                "src/helper.py",
                "src/renamed helper.py",
                "docs/feature.md",
                "tests/test_feature.py",
                "new file\nwith newline.py",
                ".gitignore",
            },
        )

    def test_advisory_includes_previous_routes_and_exits_successfully(self):
        base = self.init_git()
        self.git("mv", "src/helper.py", "src/renamed.py")
        self.route["dependencies"] = ["src/renamed.py"]
        second = copy.deepcopy(self.route)
        second["id"] = "new-feature"
        self.route["id"] = "replacement-feature"
        self.write_map([self.route, second])
        self.write("unmapped.py", "synthetic\n")
        status, output, error = self.run_main(["--base", base])
        self.assertEqual(status, 0, error)
        self.assertIn("synthetic-feature [removed]", output)
        self.assertIn("replacement-feature [added]", output)
        self.assertIn("new-feature [added]", output)
        self.assertIn("src/helper.py", output)
        self.assertIn("src/renamed.py", output)
        self.assertIn("unmapped.py", output)
        self.assertIn("advisory only", output)

    def test_base_without_map_and_invalid_revision(self):
        (self.root / memory_map.MAP_PATH).unlink()
        base = self.init_git()
        self.write_map()
        status, output, error = self.run_main(["--base", base])
        self.assertEqual(status, 0, error)
        self.assertIn("synthetic-feature [added]", output)
        status, _, error = self.run_main(["--base=--not-a-revision"])
        self.assertEqual(status, 1)
        self.assertIn("Git comparison failed", error)


if __name__ == "__main__":
    unittest.main()
