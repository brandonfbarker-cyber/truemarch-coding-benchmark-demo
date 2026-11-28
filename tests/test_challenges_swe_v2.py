"""Verify the V2 software engineering catalog and both sandbox controls."""

from collections import Counter
import json
from pathlib import Path
import unittest

from benchmark.sandbox import execute_task_sample
from benchmark.types import TaskSpec


CHALLENGES_DIR = Path(__file__).resolve().parents[1] / "challenges"


class V2SoftwareEngineeringChallengeTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.tasks = []
        for number in range(5, 17):
            prefix = f"swe-{number:02d}"
            paths = sorted(CHALLENGES_DIR.glob(f"{prefix}-*.json"))
            if len(paths) != 1:
                raise ValueError(f"Expected one {prefix} catalog file, found {paths}")

            path = paths[0]
            record = json.loads(path.read_text(encoding="utf-8"))
            record["tags"] = tuple(record.get("tags", ()))
            task = TaskSpec(**record)
            task.validate()
            if task.task_id != path.stem:
                raise ValueError(f"{path.name} declares unexpected task_id {task.task_id!r}")
            cls.tasks.append(task)

    def test_catalog_metadata_and_starter_files(self):
        self.assertEqual(len(self.tasks), 12)
        self.assertEqual(
            Counter(task.difficulty for task in self.tasks),
            {"easy": 4, "medium": 4, "hard": 4},
        )
        for task, difficulty in zip(
            self.tasks, ["easy"] * 4 + ["medium"] * 4 + ["hard"] * 4, strict=True
        ):
            with self.subTest(task_id=task.task_id):
                self.assertEqual(task.category, "software_engineering")
                self.assertEqual(task.difficulty, difficulty)
                self.assertGreaterEqual(len(task.starter_files), 2)
                self.assertIn(task.entry_file, task.starter_files)

    def test_reference_solutions_pass(self):
        for task in self.tasks:
            with self.subTest(task_id=task.task_id):
                result = execute_task_sample(task, task.reference_solution)
                self.assertEqual(result.outcome, "passed", result)
                self.assertGreaterEqual(result.tests_run, 6)

    def test_buggy_baselines_fail(self):
        for task in self.tasks:
            with self.subTest(task_id=task.task_id):
                result = execute_task_sample(task, task.buggy_baseline)
                self.assertNotEqual(result.outcome, "passed", result)
                self.assertNotEqual(result.outcome, "timeout", result)


if __name__ == "__main__":
    unittest.main()
