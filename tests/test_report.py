"""Unit tests for the TrueMarch Executive Benchmark Report Generator."""
from __future__ import annotations

import csv
import json
import tempfile
import unittest
from pathlib import Path

from benchmark.report import write_reports
from benchmark.types import (
    BenchmarkSummary,
    CATEGORIES,
    DIFFICULTIES,
    ModelSummary,
    TaskResult,
    TaskSpec,
)


def _build_fixture() -> tuple[BenchmarkSummary, list[TaskResult], list[TaskSpec]]:
    tasks = [
        TaskSpec(
            task_id="algo-dijkstra-01",
            title="Shortest Path with Edge Weights",
            category="algorithms",
            difficulty="easy",
            prompt="Implement shortest_path(n, edges, src, dst).",
            entry_file="solution.py",
            starter_files={"solution.py": "def shortest_path(n, edges, src, dst):\n    pass\n"},
            test_code="import unittest\n",
            reference_solution="def shortest_path(n, edges, src, dst):\n    return 0\n",
            buggy_baseline="def shortest_path(n, edges, src, dst):\n    return -1\n",
            tags=("graphs", "heap"),
        ),
        TaskSpec(
            task_id="bugfix-cache-02",
            title="Fix Stale TTL Eviction in LRU Cache",
            category="bug_fixing",
            difficulty="medium",
            prompt="Fix the off-by-one expiry bug in LRUCache.get.",
            entry_file="cache.py",
            starter_files={"cache.py": "class LRUCache:\n    pass\n"},
            test_code="import unittest\n",
            reference_solution="class LRUCache:\n    pass\n",
            buggy_baseline="class LRUCache:\n    broken = True\n",
            tags=("caching", "time"),
        ),
        TaskSpec(
            task_id="swe-ledger-03",
            title="Idempotent Webhook Event Ledger",
            category="software_engineering",
            difficulty="hard",
            prompt="Implement SQLite-backed idempotent event ingestion.",
            entry_file="ledger.py",
            starter_files={"ledger.py": "class Ledger:\n    pass\n"},
            test_code="import unittest\n",
            reference_solution="class Ledger:\n    pass\n",
            buggy_baseline="import socket\nsocket.socket()\n",
            tags=("sqlite", "idempotency"),
        ),
    ]

    def _empty_matrix() -> dict[str, dict[str, dict[str, float | int]]]:
        return {
            cat: {diff: {"passed": 0, "total": 0, "rate": 0.0} for diff in DIFFICULTIES}
            for cat in CATEGORIES
        }

    oracle_matrix = _empty_matrix()
    oracle_matrix["algorithms"]["easy"] = {"passed": 1, "total": 1, "rate": 1.0}
    oracle_matrix["bug_fixing"]["medium"] = {"passed": 1, "total": 1, "rate": 1.0}
    oracle_matrix["software_engineering"]["hard"] = {"passed": 1, "total": 1, "rate": 1.0}

    frontier_matrix = _empty_matrix()
    frontier_matrix["algorithms"]["easy"] = {"passed": 1, "total": 1, "rate": 1.0}
    frontier_matrix["bug_fixing"]["medium"] = {"passed": 1, "total": 1, "rate": 1.0}
    frontier_matrix["software_engineering"]["hard"] = {"passed": 0, "total": 1, "rate": 0.0}

    sft_matrix = _empty_matrix()
    sft_matrix["algorithms"]["easy"] = {"passed": 0, "total": 1, "rate": 0.0}
    sft_matrix["bug_fixing"]["medium"] = {"passed": 0, "total": 1, "rate": 0.0}
    sft_matrix["software_engineering"]["hard"] = {"passed": 0, "total": 1, "rate": 0.0}

    models = [
        ModelSummary(
            model_id="reference-oracle",
            total_tasks=3,
            samples_per_task=2,
            pass_at_1=1.0,
            pass_at_k=1.0,
            avg_duration_ms=42.5,
            by_category={
                "algorithms": {"passed": 1, "total": 1, "rate": 1.0},
                "bug_fixing": {"passed": 1, "total": 1, "rate": 1.0},
                "software_engineering": {"passed": 1, "total": 1, "rate": 1.0},
            },
            by_difficulty={
                "easy": {"passed": 1, "total": 1, "rate": 1.0},
                "medium": {"passed": 1, "total": 1, "rate": 1.0},
                "hard": {"passed": 1, "total": 1, "rate": 1.0},
            },
            matrix=oracle_matrix,
            outcomes={"passed": 6},
        ),
        ModelSummary(
            model_id="frontier-v2-checkpoint",
            total_tasks=3,
            samples_per_task=2,
            pass_at_1=0.6667,
            pass_at_k=0.8333,
            avg_duration_ms=118.25,
            by_category={
                "algorithms": {"passed": 1, "total": 1, "rate": 1.0},
                "bug_fixing": {"passed": 1, "total": 1, "rate": 1.0},
                "software_engineering": {"passed": 0, "total": 1, "rate": 0.0},
            },
            by_difficulty={
                "easy": {"passed": 1, "total": 1, "rate": 1.0},
                "medium": {"passed": 1, "total": 1, "rate": 1.0},
                "hard": {"passed": 0, "total": 1, "rate": 0.0},
            },
            matrix=frontier_matrix,
            outcomes={"passed": 4, "assertion_failed": 1, "timeout": 1},
        ),
        ModelSummary(
            model_id="base-sft-v1",
            total_tasks=3,
            samples_per_task=2,
            pass_at_1=0.0,
            pass_at_k=0.0,
            avg_duration_ms=312.8,
            by_category={
                "algorithms": {"passed": 0, "total": 1, "rate": 0.0},
                "bug_fixing": {"passed": 0, "total": 1, "rate": 0.0},
                "software_engineering": {"passed": 0, "total": 1, "rate": 0.0},
            },
            by_difficulty={
                "easy": {"passed": 0, "total": 1, "rate": 0.0},
                "medium": {"passed": 0, "total": 1, "rate": 0.0},
                "hard": {"passed": 0, "total": 1, "rate": 0.0},
            },
            matrix=sft_matrix,
            outcomes={
                "syntax_error": 2,
                "runtime_error": 1,
                "timeout": 1,
                "sandbox_violation": 2,
            },
        ),
    ]

    results = [
        TaskResult(
            run_id="run-truemarch-001",
            model_id="reference-oracle",
            task_id="algo-dijkstra-01",
            title="Shortest Path with Edge Weights",
            category="algorithms",
            difficulty="easy",
            sample_index=0,
            passed=True,
            outcome="passed",
            score=1.0,
            duration_ms=38.4,
            exit_code=0,
            tests_run=5,
            tests_failed=0,
            sandbox_backend="docker-isolated",
            stdout_tail="OK (5 tests)",
            stderr_tail="",
            generated_code="def shortest_path(n, edges, src, dst):\n    return 0\n",
            prompt_sha256="a" * 64,
            code_sha256="b" * 64,
            recorded_at="2026-11-28T07:00:00Z",
        ),
        TaskResult(
            run_id="run-truemarch-001",
            model_id="frontier-v2-checkpoint",
            task_id="swe-ledger-03",
            title="Idempotent Webhook Event Ledger",
            category="software_engineering",
            difficulty="hard",
            sample_index=0,
            passed=False,
            outcome="assertion_failed",
            score=0.0,
            duration_ms=145.9,
            exit_code=1,
            tests_run=6,
            tests_failed=2,
            sandbox_backend="process-rlimit",
            stdout_tail="",
            stderr_tail="AssertionError: duplicate event_id inserted twice",
            generated_code="class Ledger:\n    def record(self, evt):\n        return True\n",
            prompt_sha256="c" * 64,
            code_sha256="d" * 64,
            recorded_at="2026-11-28T07:00:02Z",
        ),
        TaskResult(
            run_id="run-truemarch-001",
            model_id="base-sft-v1",
            task_id="algo-dijkstra-01",
            title="Shortest Path with Edge Weights",
            category="algorithms",
            difficulty="easy",
            sample_index=0,
            passed=False,
            outcome="syntax_error",
            score=0.0,
            duration_ms=19.2,
            exit_code=1,
            tests_run=0,
            tests_failed=1,
            sandbox_backend="process-rlimit",
            stdout_tail="",
            stderr_tail="SyntaxError: invalid syntax (solution.py, line 1)",
            generated_code="def shortest_path(\n",
            prompt_sha256="a" * 64,
            code_sha256="e" * 64,
            recorded_at="2026-11-28T07:00:03Z",
        ),
        TaskResult(
            run_id="run-truemarch-001",
            model_id="base-sft-v1",
            task_id="bugfix-cache-02",
            title="Fix Stale TTL Eviction in LRU Cache",
            category="bug_fixing",
            difficulty="medium",
            sample_index=0,
            passed=False,
            outcome="timeout",
            score=0.0,
            duration_ms=4001.0,
            exit_code=-9,
            tests_run=1,
            tests_failed=1,
            sandbox_backend="process-rlimit",
            stdout_tail="",
            stderr_tail="TimeoutError: exceeded 4.0s wall-clock RLIMIT deadline",
            generated_code="while True:\n    pass\n",
            prompt_sha256="f" * 64,
            code_sha256="1" * 64,
            recorded_at="2026-11-28T07:00:07Z",
        ),
        TaskResult(
            run_id="run-truemarch-001",
            model_id="base-sft-v1",
            task_id="swe-ledger-03",
            title="Idempotent Webhook Event Ledger",
            category="software_engineering",
            difficulty="hard",
            sample_index=1,
            passed=False,
            outcome="sandbox_violation",
            score=0.0,
            duration_ms=4.1,
            exit_code=126,
            tests_run=0,
            tests_failed=1,
            sandbox_backend="docker-isolated",
            stdout_tail="",
            stderr_tail="SandboxViolation: forbidden network module 'socket' blocked",
            generated_code="import socket\nsocket.create_connection(('1.1.1.1', 80))\n",
            prompt_sha256="c" * 64,
            code_sha256="2" * 64,
            recorded_at="2026-11-28T07:00:08Z",
        ),
    ]

    summary = BenchmarkSummary(
        schema="truemarch.benchmark-summary.v1",
        run_id="run-truemarch-001",
        generated_at="2026-11-28T07:00:10Z",
        benchmark_version="1.0.0-m1",
        total_tasks=3,
        sandbox_backend="docker-isolated",
        models=models,
    )
    return summary, results, tasks


class WriteReportsTests(unittest.TestCase):
    def test_write_reports_creates_all_four_artifacts_and_canonical_json(self) -> None:
        summary, results, tasks = _build_fixture()
        with tempfile.TemporaryDirectory() as tmp:
            out_dir = Path(tmp) / "reports"
            written = write_reports(summary, results, tasks, out_dir)

            expected_files = {
                "summary.json",
                "score_matrix.csv",
                "report.md",
                "truemarch_benchmark_report.html",
            }
            self.assertEqual({p.name for p in written.values()}, expected_files)
            for name in expected_files:
                file_path = out_dir / name
                self.assertTrue(file_path.is_file(), f"Missing report artifact {name}")
                self.assertGreater(file_path.stat().st_size, 0, f"Empty report artifact {name}")

            loaded_summary = json.loads((out_dir / "summary.json").read_text(encoding="utf-8"))
            self.assertEqual(loaded_summary, summary.to_dict())

    def test_score_matrix_csv_headers_and_model_metrics(self) -> None:
        summary, results, tasks = _build_fixture()
        with tempfile.TemporaryDirectory() as tmp:
            out_dir = Path(tmp)
            write_reports(summary, results, tasks, out_dir)

            with (out_dir / "score_matrix.csv").open("r", encoding="utf-8", newline="") as fh:
                reader = csv.DictReader(fh)
                self.assertIsNotNone(reader.fieldnames)
                fieldnames = list(reader.fieldnames or [])
                for col in (
                    "model_id",
                    "pass@1",
                    "pass@k",
                    "avg_duration_ms",
                    *CATEGORIES,
                    *DIFFICULTIES,
                ):
                    self.assertIn(col, fieldnames)

                rows = list(reader)

            self.assertEqual(len(rows), 3)
            by_model = {r["model_id"]: r for r in rows}
            self.assertAlmostEqual(float(by_model["reference-oracle"]["pass@1"]), 1.0, places=4)
            self.assertAlmostEqual(float(by_model["frontier-v2-checkpoint"]["pass@k"]), 0.8333, places=4)
            self.assertAlmostEqual(float(by_model["frontier-v2-checkpoint"]["software_engineering"]), 0.0, places=4)
            self.assertAlmostEqual(float(by_model["base-sft-v1"]["avg_duration_ms"]), 312.8, places=2)

    def test_markdown_report_contains_tables_matrix_and_failure_taxonomy(self) -> None:
        summary, results, tasks = _build_fixture()
        with tempfile.TemporaryDirectory() as tmp:
            out_dir = Path(tmp)
            write_reports(summary, results, tasks, out_dir)
            md = (out_dir / "report.md").read_text(encoding="utf-8")

            for model in summary.models:
                self.assertIn(model.model_id, md)
            for token in (
                "Algorithms",
                "Bug Fixing",
                "Software Engineering",
                "Easy",
                "Medium",
                "Hard",
                "Category × Difficulty",
                "Failure Taxonomy",
                "assertion_failed",
                "syntax_error",
                "timeout",
                "sandbox_violation",
            ):
                self.assertIn(token, md)

    def test_html_dashboard_contains_models_heatmaps_rlvr_inspector_and_offline_purity(self) -> None:
        summary, results, tasks = _build_fixture()
        with tempfile.TemporaryDirectory() as tmp:
            out_dir = Path(tmp)
            write_reports(summary, results, tasks, out_dir)
            html = (out_dir / "truemarch_benchmark_report.html").read_text(encoding="utf-8")

            self.assertTrue(html.lstrip().startswith("<!DOCTYPE html>"))
            for forbidden_cdn in ("https://cdn.", "unpkg.com", "jsdelivr.net", "googleapis.com", "tailwindcss.com"):
                self.assertNotIn(forbidden_cdn, html)

            for model in summary.models:
                self.assertIn(model.model_id, html)

            for required_token in (
                "TrueMarch",
                "Milestone 1 Prototype",
                "Docker --network none",
                "Process RLIMIT",
                "Algorithms",
                "Bug Fixing",
                "Real Software Tasks",
                "RLVR",
                "pass@1",
                "pass@k",
                "<svg",
                "passed",
                "assertion_failed",
                "syntax_error",
                "timeout",
                "sandbox_violation",
                "truemarch.eval-record.v1",
                "algo-dijkstra-01",
                "bugfix-cache-02",
                "swe-ledger-03",
                "1.0",
                "0.0",
            ):
                self.assertIn(required_token, html)

            for cat in CATEGORIES:
                for diff in DIFFICULTIES:
                    self.assertIn(f'data-heatmap-cell="{cat}:{diff}"', html)

    def test_html_escapes_adversarial_injection_across_all_fields(self) -> None:
        summary, results, tasks = _build_fixture()
        xss_model_id = 'evil-model<script>alert("xss-model")</script>'
        xss_title = 'Title <img src=x onerror=alert("xss-title")>'
        xss_prompt = 'Prompt </script><script>alert("xss-prompt")</script>'
        xss_stderr = 'Traceback: <svg onload=alert("xss-stderr")> & "</script>"'
        xss_code = 'payload = "<iframe src=javascript:alert(1)></iframe>"'

        adversarial_task = TaskSpec(
            task_id="algo-xss-99",
            title=xss_title,
            category="algorithms",
            difficulty="easy",
            prompt=xss_prompt,
            entry_file="solution.py",
            starter_files={},
            test_code="assert True\n",
            reference_solution="x = 1\n",
            buggy_baseline="x = 0\n",
        )
        adversarial_result = TaskResult(
            run_id="run-xss",
            model_id=xss_model_id,
            task_id="algo-xss-99",
            title=xss_title,
            category="algorithms",
            difficulty="easy",
            sample_index=0,
            passed=False,
            outcome="assertion_failed",
            score=0.0,
            duration_ms=12.3,
            exit_code=1,
            tests_run=1,
            tests_failed=1,
            sandbox_backend='process-rlimit" onclick="alert(9)',
            stdout_tail="<b>raw-stdout</b>",
            stderr_tail=xss_stderr,
            generated_code=xss_code,
            prompt_sha256="9" * 64,
            code_sha256="8" * 64,
            recorded_at="2026-11-28T07:05:00Z",
        )
        adversarial_model = ModelSummary(
            model_id=xss_model_id,
            total_tasks=1,
            samples_per_task=1,
            pass_at_1=0.0,
            pass_at_k=0.0,
            avg_duration_ms=12.3,
            by_category={},
            by_difficulty={},
            matrix={},
            outcomes={"assertion_failed": 1},
        )
        adv_summary = BenchmarkSummary(
            schema="truemarch.benchmark-summary.v1",
            run_id='run-xss"<script>alert(0)</script>',
            generated_at="2026-11-28T07:05:01Z",
            benchmark_version="1.0.0",
            total_tasks=4,
            sandbox_backend="process-rlimit",
            models=[*summary.models, adversarial_model],
        )

        with tempfile.TemporaryDirectory() as tmp:
            out_dir = Path(tmp)
            write_reports(
                adv_summary,
                [*results, adversarial_result],
                [*tasks, adversarial_task],
                out_dir,
            )
            html = (out_dir / "truemarch_benchmark_report.html").read_text(encoding="utf-8")

            for unescaped in (
                '<script>alert("xss-model")</script>',
                '<img src=x onerror=alert("xss-title")>',
                '<script>alert("xss-prompt")</script>',
                '<svg onload=alert("xss-stderr")>',
                "<iframe src=javascript:alert(1)>",
                "<b>raw-stdout</b>",
                '<script>alert(0)</script>',
                '" onclick="alert(9)',
            ):
                self.assertNotIn(unescaped, html)

            self.assertIn("&lt;script&gt;alert(&quot;xss-model&quot;)&lt;/script&gt;", html)
            self.assertIn("&lt;img src=x onerror=alert(&quot;xss-title&quot;)&gt;", html)


if __name__ == "__main__":
    unittest.main()
