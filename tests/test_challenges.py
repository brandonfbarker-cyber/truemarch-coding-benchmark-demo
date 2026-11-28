"""Verify the catalog and execute its checked-in controls in fresh workspaces."""

import json
from pathlib import Path
import subprocess
import sys
from tempfile import TemporaryDirectory
import unittest

from benchmark.loader import load_tasks
from benchmark.types import CATEGORIES, DIFFICULTIES, TaskSpec


class ChallengeCatalogTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.tasks = load_tasks()

    def test_catalog_covers_every_category_and_difficulty(self):
        self.assertEqual(len(self.tasks), 50)
        task_ids = [task.task_id for task in self.tasks]
        self.assertEqual(task_ids, sorted(set(task_ids)))
        expected_by_category = {
            "algorithms": 18,
            "bug_fixing": 16,
            "software_engineering": 16,
        }
        for category in CATEGORIES:
            self.assertEqual(
                sum(task.category == category for task in self.tasks),
                expected_by_category[category],
            )
        self.assertEqual(
            {(task.category, task.difficulty) for task in self.tasks},
            {(category, difficulty) for category in CATEGORIES for difficulty in DIFFICULTIES},
        )

    def test_custom_catalog_uses_task_ids_for_order_and_converts_tags(self):
        record = self.tasks[0].to_dict()
        with TemporaryDirectory() as directory:
            catalog = Path(directory)
            (catalog / "a.json").write_text(
                json.dumps(dict(record, task_id="last", tags=["sample"])), encoding="utf-8"
            )
            (catalog / "z.json").write_text(
                json.dumps(dict(record, task_id="first")), encoding="utf-8"
            )
            tasks = load_tasks(catalog)

        self.assertEqual([task.task_id for task in tasks], ["first", "last"])
        self.assertEqual(tasks[1].tags, ("sample",))

    def test_duplicate_task_ids_are_rejected(self):
        with TemporaryDirectory() as directory:
            catalog = Path(directory)
            record = json.dumps(self.tasks[0].to_dict())
            for name in ["a.json", "b.json"]:
                (catalog / name).write_text(record, encoding="utf-8")
            with self.assertRaisesRegex(ValueError, "Duplicate task_id"):
                load_tasks(catalog)

    def test_all_reference_solutions_pass(self):
        for task in self.tasks:
            with self.subTest(task_id=task.task_id):
                result = self._run_control(task, task.reference_solution, task.timeout_sec)
                self.assertEqual(result.returncode, 0, result.stdout + result.stderr)

    def test_all_buggy_baselines_fail(self):
        for task in self.tasks:
            with self.subTest(task_id=task.task_id):
                result = self._run_control(task, task.buggy_baseline, 2)
                self.assertNotEqual(result.returncode, 0, result.stdout + result.stderr)

    @staticmethod
    def _run_control(task: TaskSpec, source: str, timeout: float) -> subprocess.CompletedProcess[str]:
        with TemporaryDirectory() as directory:
            workspace = Path(directory)
            files = {
                **task.starter_files,
                task.entry_file: source,
                "test_harness.py": task.test_code,
            }
            for filename, content in files.items():
                path = workspace / filename
                path.parent.mkdir(parents=True, exist_ok=True)
                path.write_text(content, encoding="utf-8")

            return subprocess.run(
                [sys.executable, "-B", "test_harness.py"],
                cwd=workspace,
                stdin=subprocess.DEVNULL,
                capture_output=True,
                text=True,
                timeout=timeout,
                check=False,
            )


if __name__ == "__main__":
    unittest.main()
