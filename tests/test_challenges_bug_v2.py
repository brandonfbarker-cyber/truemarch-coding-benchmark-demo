"""Verify the v2 bug_fixing challenges bug-05..bug-16: schema, mix, and sandboxed controls."""

import json
from pathlib import Path
import sys
import unittest

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from benchmark.sandbox import check_forbidden_patterns, execute_task_sample  # noqa: E402
from benchmark.types import TaskSpec  # noqa: E402

EXPECTED = {
    "bug-05-csv-quote-unescape": ("easy", "csv_lexer.py"),
    "bug-06-pagination-cursor-hmac": ("easy", "cursor.py"),
    "bug-07-sliding-rate-counter": ("easy", "limiter.py"),
    "bug-08-markdown-heading-slugger": ("easy", "slugger.py"),
    "bug-09-cron-next-occurrence": ("medium", "cron.py"),
    "bug-10-json-patch-pointer": ("medium", "jsonpatch.py"),
    "bug-11-deadlock-lock-manager": ("medium", "locks.py"),
    "bug-12-merkle-inclusion-proof": ("medium", "merkle.py"),
    "bug-13-double-entry-ledger": ("medium", "ledger.py"),
    "bug-14-mvcc-snapshot-isolation": ("hard", "mvcc.py"),
    "bug-15-raft-log-truncation": ("hard", "raft_node.py"),
    "bug-16-btree-leaf-rebalance": ("hard", "bptree.py"),
}
SUPPORT_FILES = {
    "bug-14-mvcc-snapshot-isolation": "mvcc_types.py",
    "bug-15-raft-log-truncation": "raft_types.py",
}


def load(task_id):
    record = json.loads((ROOT / "challenges" / f"{task_id}.json").read_text(encoding="utf-8"))
    record["tags"] = tuple(record.get("tags", ()))
    return TaskSpec(**record)


class BugV2CatalogTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.tasks = {task_id: load(task_id) for task_id in EXPECTED}

    def test_schema_and_difficulty_mix(self):
        counts = {"easy": 0, "medium": 0, "hard": 0}
        for task_id, task in self.tasks.items():
            with self.subTest(task_id=task_id):
                task.validate()
                difficulty, entry = EXPECTED[task_id]
                self.assertEqual(task.task_id, task_id)
                self.assertEqual(task.category, "bug_fixing")
                self.assertEqual(task.difficulty, difficulty)
                self.assertEqual(task.entry_file, entry)
                self.assertEqual(task.starter_files[entry], task.buggy_baseline)
                self.assertNotEqual(task.reference_solution, task.buggy_baseline)
                if task_id in SUPPORT_FILES:
                    self.assertIn(SUPPORT_FILES[task_id], task.starter_files)
                counts[task.difficulty] += 1
        self.assertEqual(counts, {"easy": 4, "medium": 5, "hard": 3})

    def test_code_passes_static_sandbox_screen(self):
        for task_id, task in self.tasks.items():
            sources = [task.reference_solution, task.test_code, *task.starter_files.values()]
            for source in sources:
                with self.subTest(task_id=task_id):
                    self.assertEqual(check_forbidden_patterns(source), [])

    def test_reference_solutions_pass(self):
        for task_id, task in self.tasks.items():
            with self.subTest(task_id=task_id):
                result = execute_task_sample(task, task.reference_solution)
                self.assertEqual(result.outcome, "passed", result.stderr[-1500:])
                self.assertGreater(result.tests_run, 0)

    def test_buggy_baselines_fail_cleanly(self):
        for task_id, task in self.tasks.items():
            with self.subTest(task_id=task_id):
                result = execute_task_sample(task, task.buggy_baseline)
                self.assertNotEqual(result.outcome, "passed")
                self.assertNotIn(result.outcome, ("timeout", "sandbox_violation"), result.stderr[-800:])
                self.assertGreater(result.tests_failed, 0)


if __name__ == "__main__":
    unittest.main()
