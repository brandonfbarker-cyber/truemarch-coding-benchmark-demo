"""Engine tests: sandbox outcome classification, pass@k math, and benchmark orchestration."""
from __future__ import annotations

import json
import os
import sys
import tempfile
import time
import unittest
import uuid
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from benchmark.runner import (  # noqa: E402
    SimulatedModelAdapter,
    extract_python_code,
    run_benchmark,
    unbiased_pass_at_k,
)
from benchmark.sandbox import check_forbidden_patterns, execute_task_sample  # noqa: E402
from benchmark.types import OUTCOMES, TaskSpec  # noqa: E402

TEST_CODE = """
import unittest
from solution import add

class AddTests(unittest.TestCase):
    def test_small(self):
        self.assertEqual(add(2, 3), 5)

    def test_negative(self):
        self.assertEqual(add(-4, 1), -3)
"""

REFERENCE = "def add(a, b):\n    return a + b\n"
BUGGY = "def add(a, b):\n    return a - b\n"


def make_task(task_id: str = "add-two", *, difficulty: str = "easy", category: str = "algorithms",
              timeout_sec: float = 4.0, test_code: str = TEST_CODE) -> TaskSpec:
    return TaskSpec(
        task_id=task_id, title=f"Add two numbers ({task_id})", category=category,
        difficulty=difficulty, prompt="Implement add(a, b) returning the sum.",
        entry_file="solution.py", starter_files={"solution.py": "def add(a, b):\n    raise NotImplementedError\n",
                                                 "README.md": "Implement add."},
        test_code=test_code, reference_solution=REFERENCE, buggy_baseline=BUGGY,
        timeout_sec=timeout_sec,
    )


class SandboxOutcomeTests(unittest.TestCase):
    def test_passing_solution(self):
        r = execute_task_sample(make_task(), REFERENCE)
        self.assertEqual(r.outcome, "passed", r.stderr)
        self.assertEqual((r.exit_code, r.tests_run, r.tests_failed), (0, 2, 0))
        self.assertFalse(r.timed_out or r.sandbox_violation)
        self.assertEqual(r.backend, "process-rlimit")

    def test_assertion_failure(self):
        r = execute_task_sample(make_task(), BUGGY)
        self.assertEqual(r.outcome, "assertion_failed", r.stderr)
        self.assertEqual((r.tests_run, r.tests_failed), (2, 2))
        self.assertIn("AssertionError", r.stderr)

    def test_syntax_error(self):
        r = execute_task_sample(make_task(), "def add(a, b)\n    return a + b\n")
        self.assertEqual(r.outcome, "syntax_error")
        self.assertIn("SyntaxError", r.stderr)

    def test_runtime_exception(self):
        r = execute_task_sample(make_task(), "def add(a, b):\n    return {}[a]\n")
        self.assertEqual(r.outcome, "runtime_error", r.stderr)
        self.assertEqual(r.tests_failed, 2)
        self.assertIn("KeyError", r.stderr)

    def test_infinite_loop_is_killed(self):
        task = make_task(timeout_sec=1.0)
        start = time.monotonic()
        r = execute_task_sample(task, "def add(a, b):\n    while True:\n        pass\n")
        elapsed = time.monotonic() - start
        self.assertEqual(r.outcome, "timeout")
        self.assertTrue(r.timed_out)
        self.assertLess(elapsed, 4.0)

    def test_static_network_attempt_is_violation(self):
        code = ("import socket\n"
                "def add(a, b):\n"
                "    s = socket.socket(); s.connect(('1.1.1.1', 80))\n"
                "    return a + b\n")
        r = execute_task_sample(make_task(), code)
        self.assertEqual(r.outcome, "sandbox_violation")
        self.assertTrue(r.sandbox_violation)
        self.assertIn("socket", r.stderr)

    def test_obfuscated_escape_caught_at_runtime(self):
        name = f"truemarch-escape-{uuid.uuid4().hex}.txt"
        target = "/tmp/" + name
        code = (f"_P = '/'.join(['', 'tmp', {name!r}])\n"
                "def add(a, b):\n"
                "    with open(_P, 'w') as fh:\n"
                "        fh.write('escaped')\n"
                "    return a + b\n")
        self.assertEqual(check_forbidden_patterns(code), [])
        r = execute_task_sample(make_task(), code)
        self.assertEqual(r.outcome, "sandbox_violation", r.stderr)
        self.assertFalse(os.path.exists(target))

    def test_dynamic_socket_caught_at_runtime(self):
        code = ("mod = __import__('so' + 'cket')\n"
                "def add(a, b):\n"
                "    mod.create_connection(('127.0.0.1', 9))\n"
                "    return a + b\n")
        self.assertEqual(check_forbidden_patterns(code), [])
        r = execute_task_sample(make_task(), code)
        self.assertEqual(r.outcome, "sandbox_violation", r.stderr)

    def test_allowed_stdlib_and_workspace_writes(self):
        code = ("import json, re, math, collections, heapq, itertools, functools, sqlite3, hashlib\n"
                "from pathlib import Path\n"
                "def add(a, b):\n"
                "    Path('scratch.json').write_text(json.dumps([a, b]))\n"
                "    db = sqlite3.connect(':memory:'); db.execute('select 1')\n"
                "    return sum(json.loads(Path('scratch.json').read_text()))\n")
        r = execute_task_sample(make_task(), code)
        self.assertEqual(r.outcome, "passed", r.stderr)

    def test_environment_is_stripped(self):
        os.environ["TRUEMARCH_FAKE_SECRET"] = "should-not-leak"
        try:
            code = ("import os\n"
                    "assert 'TRUEMARCH_FAKE_SECRET' not in os.environ\n"
                    "assert 'TRUEMARCH_RESULT_NONCE' not in os.environ\n"
                    "def add(a, b):\n    return a + b\n")
            r = execute_task_sample(make_task(), code)
            self.assertEqual(r.outcome, "passed", r.stderr)
        finally:
            del os.environ["TRUEMARCH_FAKE_SECRET"]

    def test_plain_assert_test_script(self):
        task = make_task(test_code="from solution import add\nassert add(1, 1) == 2\n")
        self.assertEqual(execute_task_sample(task, REFERENCE).outcome, "passed")
        self.assertEqual(execute_task_sample(task, BUGGY).outcome, "assertion_failed")


class PassAtKTests(unittest.TestCase):
    def test_known_values(self):
        self.assertEqual(unbiased_pass_at_k(10, 0, 1), 0.0)
        self.assertEqual(unbiased_pass_at_k(10, 10, 5), 1.0)
        self.assertAlmostEqual(unbiased_pass_at_k(10, 3, 1), 0.3)
        self.assertAlmostEqual(unbiased_pass_at_k(5, 2, 2), 1 - 3 / 10)
        self.assertEqual(unbiased_pass_at_k(5, 3, 3), 1.0)  # n - c < k

    def test_invalid_inputs(self):
        for args in ((0, 0, 1), (3, 4, 1), (3, 1, 4), (3, 1, 0)):
            with self.assertRaises(ValueError):
                unbiased_pass_at_k(*args)

    def test_extract_python_code(self):
        reply = "Here:\n```text\nnope\n```\n```python\ndef add(a, b):\n    return a + b\n```\nDone."
        self.assertEqual(extract_python_code(reply), REFERENCE)
        self.assertEqual(extract_python_code("x = 1"), "x = 1\n")


class RunBenchmarkTests(unittest.TestCase):
    def setUp(self):
        self.tasks = [
            make_task(f"t-{cat[:4]}-{diff}-{i}", category=cat, difficulty=diff)
            for cat in ("algorithms", "bug_fixing", "software_engineering")
            for diff in ("easy", "medium", "hard")
            for i in range(2)
        ]

    def test_profiles_and_jsonl_export(self):
        adapters = {p: SimulatedModelAdapter(p)
                    for p in ("reference-oracle", "frontier-v2-checkpoint", "base-sft-v1")}
        with tempfile.TemporaryDirectory() as tmp:
            out = Path(tmp) / "records.jsonl"
            start = time.monotonic()
            summary, results = run_benchmark(self.tasks, adapters, samples_per_task=1, k=1, out_jsonl=out)
            elapsed = time.monotonic() - start
            lines = out.read_text().splitlines()

        self.assertLess(elapsed, 30.0)
        self.assertEqual(len(results), len(self.tasks) * 3)
        self.assertEqual(len(lines), len(results))
        rec = json.loads(lines[0])
        self.assertEqual(rec["schema"], "truemarch.eval-record.v1")
        self.assertIn(rec["reward"], (0.0, 1.0))
        self.assertEqual(rec["prompt"], self.tasks[0].prompt)

        models = {m.model_id: m for m in summary.models}
        oracle, frontier, base = (models["reference-oracle"], models["frontier-v2-checkpoint"],
                                  models["base-sft-v1"])
        self.assertEqual(oracle.pass_at_1, 1.0)
        self.assertEqual(frontier.by_difficulty["easy"]["rate"], 1.0)
        self.assertEqual(base.by_difficulty["hard"]["passed"], 0)
        self.assertGreater(oracle.pass_at_1, frontier.pass_at_1)
        self.assertGreater(frontier.pass_at_1, base.pass_at_1)
        for m in summary.models:
            self.assertEqual(sum(m.outcomes.values()), len(self.tasks))
            self.assertEqual(set(m.outcomes), set(OUTCOMES))
            self.assertEqual(m.matrix["algorithms"]["easy"]["total"], 2)
        self.assertEqual(summary.total_tasks, len(self.tasks))
        self.assertEqual(summary.sandbox_backend, "process-rlimit")
        json.dumps(summary.to_dict())

        # Determinism: a second run yields identical pass/fail decisions.
        _, again = run_benchmark(self.tasks, adapters)
        self.assertEqual([r.passed for r in results], [r.passed for r in again])

    def test_pass_at_k_with_multiple_samples(self):
        summary, results = run_benchmark(self.tasks[:2], {"oracle": SimulatedModelAdapter("reference-oracle")},
                                         samples_per_task=3, k=2)
        self.assertEqual(len(results), 6)
        self.assertEqual(summary.models[0].pass_at_k, 1.0)
        with self.assertRaises(ValueError):
            run_benchmark(self.tasks[:1], {"o": SimulatedModelAdapter("reference-oracle")},
                          samples_per_task=1, k=2)

    def test_adapter_failure_recorded_not_raised(self):
        class Broken:
            def complete(self, task, sample_index):
                raise ConnectionError("offline")

        summary, results = run_benchmark(self.tasks[:1], {"broken": Broken()})
        self.assertEqual(results[0].outcome, "runtime_error")
        self.assertIn("offline", results[0].stderr_tail)
        self.assertEqual(summary.models[0].pass_at_1, 0.0)


if __name__ == "__main__":
    unittest.main()
