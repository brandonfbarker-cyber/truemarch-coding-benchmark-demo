"""Verify the V2 algorithm catalog using the benchmark sandbox."""

from collections import Counter
import json
from pathlib import Path
import unittest

from benchmark.sandbox import execute_task_sample
from benchmark.types import TaskSpec


CHALLENGES_DIR = Path(__file__).resolve().parents[1] / "challenges"
ALGORITHM_NUMBERS = range(5, 19)


class V2AlgorithmChallengeTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.tasks = []
        for number in ALGORITHM_NUMBERS:
            paths = sorted(CHALLENGES_DIR.glob(f"alg-{number:02d}-*.json"))
            if len(paths) != 1:
                raise ValueError(f"Expected one catalog file for alg-{number:02d}, found {paths}")
            path = paths[0]
            record = json.loads(path.read_text(encoding="utf-8"))
            record["tags"] = tuple(record.get("tags", ()))
            task = TaskSpec(**record)
            task.validate()
            if task.task_id != path.stem:
                raise ValueError(f"Expected task_id {path.stem!r}, got {task.task_id!r}")
            cls.tasks.append(task)

    def test_catalog_metadata(self):
        self.assertEqual(len(self.tasks), 14)
        self.assertEqual(
            Counter(task.difficulty for task in self.tasks),
            {"easy": 5, "medium": 4, "hard": 5},
        )
        self.assertEqual(
            [task.difficulty for task in self.tasks],
            ["easy"] * 5 + ["medium"] * 4 + ["hard"] * 5,
        )
        for task in self.tasks:
            with self.subTest(task_id=task.task_id):
                self.assertEqual(task.category, "algorithms")
                self.assertEqual(task.entry_file, "solution.py")
                self.assertEqual(task.starter_files, {})
                self.assertEqual(task.timeout_sec, 4.0)
                self.assertEqual(task.memory_mb, 256)

    def test_reference_solutions_pass(self):
        for task in self.tasks:
            with self.subTest(task_id=task.task_id):
                result = execute_task_sample(task, task.reference_solution)
                self.assertEqual(result.outcome, "passed", repr(result))

    def test_buggy_baselines_fail(self):
        for task in self.tasks:
            with self.subTest(task_id=task.task_id):
                result = execute_task_sample(task, task.buggy_baseline)
                self.assertNotEqual(result.outcome, "passed", repr(result))


if __name__ == "__main__":
    unittest.main()
