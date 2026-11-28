"""Deterministic unit tests for V2 post-training factory, contamination audit, and CLI adapters."""
from __future__ import annotations

import hashlib
import json
import subprocess
import tempfile
import time
import unittest
from pathlib import Path
from unittest.mock import patch

from benchmark.cli_adapters import (
    ClaudeCLIAdapter,
    CodexCLIAdapter,
    run_parallel_benchmark,
)
from benchmark.contamination import audit_task_catalog, write_contamination_audit
from benchmark.loader import load_tasks
from benchmark.post_training import compute_dense_reward, export_post_training_suite
from benchmark.runner import (
    SYSTEM_PROMPT,
    SimulatedModelAdapter,
    _user_prompt,
    extract_python_code,
    run_benchmark,
)
from benchmark.types import BenchmarkSummary, ModelSummary, TaskResult, TaskSpec


def _sha256_str(text: str) -> str:
    return hashlib.sha256(text.encode("utf-8")).hexdigest()


def _sha256_file(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def _make_result(
    *,
    task: TaskSpec,
    model_id: str = "model-a",
    sample_index: int = 0,
    passed: bool = False,
    outcome: str = "assertion_failed",
    tests_run: int = 4,
    tests_failed: int = 2,
    code: str = "def solve(x):\n    return x\n",
    stderr_tail: str = "AssertionError: mismatch",
    duration_ms: float = 25.0,
) -> TaskResult:
    return TaskResult(
        run_id="tm-v2-test-run",
        model_id=model_id,
        task_id=task.task_id,
        title=task.title,
        category=task.category,
        difficulty=task.difficulty,
        sample_index=sample_index,
        passed=passed,
        outcome=outcome,
        score=1.0 if passed else 0.0,
        duration_ms=duration_ms,
        exit_code=0 if passed else 1,
        tests_run=tests_run,
        tests_failed=tests_failed,
        sandbox_backend="process-rlimit",
        stdout_tail="OK" if passed else "",
        stderr_tail="" if passed else stderr_tail,
        generated_code=code,
        prompt_sha256=_sha256_str(task.prompt),
        code_sha256=_sha256_str(code),
        recorded_at="2026-11-28T10:00:00Z",
    )


class V2PostTrainingTests(unittest.TestCase):
    def _sample_tasks(self) -> tuple[TaskSpec, TaskSpec]:
        t1 = TaskSpec(
            task_id="algo-two-sum-v2",
            title="Two Sum Indices",
            category="algorithms",
            difficulty="easy",
            prompt="Return indices (i, j) whose values sum to target.",
            entry_file="solution.py",
            starter_files={"solution.py": "def two_sum(nums, target):\n    pass\n"},
            test_code=(
                "import unittest\nfrom solution import two_sum\n"
                "class T(unittest.TestCase):\n"
                "    def test_basic(self):\n"
                "        self.assertEqual(two_sum([2, 7], 9), (0, 1))\n"
            ),
            reference_solution=(
                "def two_sum(nums, target):\n"
                "    seen = {}\n"
                "    for idx, val in enumerate(nums):\n"
                "        if target - val in seen:\n"
                "            return (seen[target - val], idx)\n"
                "        seen[val] = idx\n"
                "    return (-1, -1)\n"
            ),
            buggy_baseline="def two_sum(nums, target):\n    return (0, 0)\n",
        )
        t2 = TaskSpec(
            task_id="swe-token-bucket-v2",
            title="Deterministic Token Bucket Limiter",
            category="software_engineering",
            difficulty="hard",
            prompt="Implement TokenBucket.allow(now, tokens).",
            entry_file="limiter.py",
            starter_files={"limiter.py": "class TokenBucket:\n    pass\n"},
            test_code=(
                "import unittest\nfrom limiter import TokenBucket\n"
                "class T(unittest.TestCase):\n"
                "    def test_allow(self):\n"
                "        self.assertTrue(True)\n"
            ),
            reference_solution=(
                "class TokenBucket:\n"
                "    def __init__(self, rate, capacity):\n"
                "        self.rate = float(rate)\n"
                "        self.capacity = float(capacity)\n"
                "        self.tokens = float(capacity)\n"
                "        self.updated = 0.0\n"
                "    def allow(self, now, cost=1.0):\n"
                "        delta = max(0.0, now - self.updated)\n"
                "        self.tokens = min(self.capacity, self.tokens + delta * self.rate)\n"
                "        self.updated = now\n"
                "        if self.tokens >= cost:\n"
                "            self.tokens -= cost\n"
                "            return True\n"
                "        return False\n"
            ),
            buggy_baseline="class TokenBucket:\n    pass\n",
        )
        return t1, t2

    def test_compute_dense_reward_tiers(self) -> None:
        t1, _ = self._sample_tasks()

        r_pass = _make_result(task=t1, passed=True, outcome="passed", tests_run=5, tests_failed=0)
        self.assertEqual(compute_dense_reward(r_pass), 1.0)

        r_syn = _make_result(
            task=t1, passed=False, outcome="syntax_error", tests_run=4, tests_failed=0, code="def x(:\n"
        )
        self.assertEqual(compute_dense_reward(r_syn), 0.0)

        r_sbx = _make_result(
            task=t1, passed=False, outcome="sandbox_violation", tests_run=4, tests_failed=0
        )
        self.assertEqual(compute_dense_reward(r_sbx), 0.0)

        r_partial = _make_result(
            task=t1, passed=False, outcome="assertion_failed", tests_run=4, tests_failed=1
        )
        self.assertAlmostEqual(compute_dense_reward(r_partial), 0.375, places=6)

        r_zero_passed = _make_result(
            task=t1, passed=False, outcome="assertion_failed", tests_run=4, tests_failed=4
        )
        self.assertEqual(compute_dense_reward(r_zero_passed), 0.0)

        r_import_err = _make_result(
            task=t1,
            passed=False,
            outcome="runtime_error",
            tests_run=0,
            tests_failed=0,
            code="import missing_internal_dep\n",
        )
        self.assertAlmostEqual(compute_dense_reward(r_import_err), 0.05, places=6)

        r_empty = _make_result(
            task=t1,
            passed=False,
            outcome="runtime_error",
            tests_run=0,
            tests_failed=0,
            code="",
        )
        self.assertEqual(compute_dense_reward(r_empty), 0.0)

    def test_export_post_training_suite_rlvr_dpo_sft_and_manifest(self) -> None:
        t1, t2 = self._sample_tasks()
        tasks = [t1, t2]

        pass_code_a = t1.reference_solution
        pass_code_b = t1.reference_solution + "\n# verified variant\n"
        results: list[TaskResult] = [
            # Duplicate code_sha256 across two models -> SFT & DPO chosen must deduplicate!
            _make_result(
                task=t1, model_id="oracle", sample_index=0, passed=True, outcome="passed",
                tests_run=4, tests_failed=0, code=pass_code_a,
            ),
            _make_result(
                task=t1, model_id="frontier", sample_index=0, passed=True, outcome="passed",
                tests_run=4, tests_failed=0, code=pass_code_a,
            ),
            _make_result(
                task=t1, model_id="frontier", sample_index=1, passed=True, outcome="passed",
                tests_run=4, tests_failed=0, code=pass_code_b,
            ),
            # Empty crash completion -> must NOT enter DPO rejected pairs
            _make_result(
                task=t1, model_id="crash-adapter", sample_index=0, passed=False,
                outcome="runtime_error", tests_run=0, tests_failed=0, code="",
            ),
        ]
        # Add 6 distinct non-empty failing completions on t1 -> 2 chosen * 6 rejected = 12 candidate pairs, capped at 8!
        for idx in range(6):
            results.append(
                _make_result(
                    task=t1,
                    model_id="base-sft",
                    sample_index=idx,
                    passed=False,
                    outcome="assertion_failed" if idx < 5 else "syntax_error",
                    tests_run=5,
                    tests_failed=idx + 1 if idx < 5 else 5,
                    code=(
                        f"def two_sum(nums, target):\n    return ({idx}, {idx + 1})\n"
                        if idx < 5
                        else "def broken(:\n"
                    ),
                )
            )
        # Task 2: two identical passing completions (zero reward variance -> grpo_advantage == 0.0)
        results.append(
            _make_result(
                task=t2, model_id="oracle", sample_index=0, passed=True, outcome="passed",
                tests_run=3, tests_failed=0, code=t2.reference_solution,
            )
        )
        results.append(
            _make_result(
                task=t2, model_id="frontier", sample_index=0, passed=True, outcome="passed",
                tests_run=3, tests_failed=0, code=t2.reference_solution,
            )
        )

        summary = BenchmarkSummary(
            schema="truemarch.benchmark-summary.v1",
            run_id="tm-v2-test-run",
            generated_at="2026-11-28T10:00:05Z",
            benchmark_version="2.0.0",
            total_tasks=2,
            sandbox_backend="process-rlimit",
            models=[
                ModelSummary(
                    model_id="oracle",
                    total_tasks=2,
                    samples_per_task=1,
                    pass_at_1=1.0,
                    pass_at_k=1.0,
                    avg_duration_ms=25.0,
                    by_category={},
                    by_difficulty={},
                    matrix={},
                    outcomes={"passed": 2},
                )
            ],
        )

        with tempfile.TemporaryDirectory() as tmp:
            out_dir = Path(tmp) / "post_training"
            manifest = export_post_training_suite(summary, results, tasks, out_dir)

            paths = manifest["paths"]
            self.assertEqual(
                set(paths.keys()),
                {"rlvr_jsonl", "dpo_jsonl", "sft_jsonl", "post_training_manifest"},
            )
            for p in paths.values():
                self.assertIsInstance(p, Path)
                self.assertTrue(p.is_file())

            # 1. RLVR GRPO rollouts
            rlvr_rows = [
                json.loads(line)
                for line in paths["rlvr_jsonl"].read_text(encoding="utf-8").splitlines()
                if line.strip()
            ]
            self.assertEqual(len(rlvr_rows), len(results))
            sort_keys = [(r["task_id"], r["model_id"], r["sample_index"]) for r in rlvr_rows]
            self.assertEqual(sort_keys, sorted(sort_keys))
            t1_advs = [r["grpo_advantage"] for r in rlvr_rows if r["task_id"] == t1.task_id]
            self.assertAlmostEqual(sum(t1_advs), 0.0, places=4)
            self.assertGreater(max(t1_advs), 0.0)
            self.assertLess(min(t1_advs), 0.0)
            t2_advs = [r["grpo_advantage"] for r in rlvr_rows if r["task_id"] == t2.task_id]
            self.assertEqual(t2_advs, [0.0, 0.0])
            t1_first = next(r for r in rlvr_rows if r["task_id"] == t1.task_id)
            self.assertEqual(t1_first["schema"], "truemarch.rlvr-grpo.v1")
            self.assertEqual(t1_first["system_prompt"], SYSTEM_PROMPT)
            self.assertEqual(t1_first["user_prompt"], _user_prompt(t1))
            self.assertEqual(t1_first["entry_file"], "solution.py")

            # 2. DPO preference pairs (capped at 8 for t1, 0 for t2 since t2 has no failures)
            dpo_rows = [
                json.loads(line)
                for line in paths["dpo_jsonl"].read_text(encoding="utf-8").splitlines()
                if line.strip()
            ]
            self.assertEqual(len(dpo_rows), 8)
            self.assertEqual(manifest["dpo_pair_count"], 8)
            self.assertEqual(manifest["dpo_tasks_covered"], 1)
            margins = [r["reward_margin"] for r in dpo_rows]
            self.assertEqual(margins, sorted(margins, reverse=True))
            self.assertEqual(margins[0], 1.0)
            for row in dpo_rows:
                self.assertEqual(row["schema"], "truemarch.dpo-pair.v1")
                self.assertTrue(row["rejected"].strip())

            # 3. SFT gold trajectories (2 unique passing AST-valid completions on t1 + 1 on t2 = 3)
            sft_rows = [
                json.loads(line)
                for line in paths["sft_jsonl"].read_text(encoding="utf-8").splitlines()
                if line.strip()
            ]
            self.assertEqual(len(sft_rows), 3)
            self.assertEqual(manifest["sft_gold_count"], 3)
            self.assertEqual(manifest["sft_tasks_covered"], 2)
            for row in sft_rows:
                self.assertEqual(row["schema"], "truemarch.sft-gold.v1")
                self.assertEqual([m["role"] for m in row["messages"]], ["system", "user", "assistant"])
                extracted = extract_python_code(row["messages"][2]["content"])
                self.assertTrue(extracted.strip())

            # 4. Manifest SHA-256 and byte counts match disk
            disk_manifest = json.loads(paths["post_training_manifest"].read_text(encoding="utf-8"))
            self.assertEqual(disk_manifest["schema"], "truemarch.post-training-manifest.v1")
            self.assertEqual(disk_manifest["rlvr_rollout_count"], len(results))
            for artifact_info in disk_manifest["artifacts"].values():
                art_path = Path(artifact_info["path"])
                self.assertEqual(artifact_info["sha256"], _sha256_file(art_path))
                self.assertEqual(artifact_info["bytes"], art_path.stat().st_size)


class ContaminationAuditTests(unittest.TestCase):
    def test_live_catalog_is_clean_and_writes_audit_json(self) -> None:
        tasks = load_tasks()
        self.assertGreaterEqual(len(tasks), 12)
        with tempfile.TemporaryDirectory() as tmp:
            out_path = Path(tmp) / "contamination_audit.json"
            report = write_contamination_audit(tasks, out_path)
            self.assertTrue(out_path.is_file())
            loaded = json.loads(out_path.read_text(encoding="utf-8"))
            self.assertEqual(loaded, report)

        self.assertEqual(report["schema"], "truemarch.contamination-audit.v1")
        self.assertTrue(report["clean"])
        self.assertEqual(report["total_tasks"], len(tasks))
        self.assertEqual(report["duplicate_task_ids"], [])
        self.assertEqual(report["duplicate_prompt_hashes"], [])
        self.assertEqual(report["duplicate_test_hashes"], [])
        self.assertEqual(report["near_duplicate_pairs"], [])
        self.assertEqual(report["sandbox_policy_violations"], [])
        self.assertLessEqual(report["max_pairwise_ast_jaccard"], 0.85)
        self.assertGreater(report["avg_test_assertions_per_task"], 1.0)
        self.assertEqual(len(report["suite_manifest_sha256"]), 64)
        self.assertEqual(len(report["task_fingerprints"]), len(tasks))

    def test_detects_renamed_ast_clones_duplicates_and_sandbox_violations(self) -> None:
        code_a = (
            '"""Docstring A."""\n'
            "def compute_ways(limit_n, steps):\n"
            "    dp = [0] * (limit_n + 1)\n"
            "    dp[0] = 1\n"
            "    for idx in range(1, limit_n + 1):\n"
            "        for step in steps:\n"
            "            if idx >= step:\n"
            "                dp[idx] = dp[idx] + dp[idx - step]\n"
            "    return dp[limit_n]\n"
        )
        code_b = (
            '"""Completely different docstring."""\n'
            "def count_paths(target, jumps):\n"
            "    table = [0] * (target + 1)\n"
            "    table[0] = 1\n"
            "    for pos in range(1, target + 1):\n"
            "        for jmp in jumps:\n"
            "            if pos >= jmp:\n"
            "                table[pos] = table[pos] + table[pos - jmp]\n"
            "    return table[target]\n"
        )
        t_a = TaskSpec(
            task_id="clone-a",
            title="Ways A",
            category="algorithms",
            difficulty="easy",
            prompt="Count ways to reach N.",
            entry_file="sol.py",
            starter_files={"sol.py": "import socket\n"},
            test_code="assert True\n",
            reference_solution=code_a,
            buggy_baseline="pass\n",
        )
        t_b = TaskSpec(
            task_id="clone-b",
            title="Ways B",
            category="algorithms",
            difficulty="medium",
            prompt="  count   ways to reach n.  ",
            entry_file="sol.py",
            starter_files={"sol.py": "pass\n"},
            test_code="assert True\n",
            reference_solution=code_b,
            buggy_baseline="pass\n",
        )
        audit = audit_task_catalog([t_a, t_b])
        self.assertFalse(audit["clean"])
        self.assertEqual(len(audit["duplicate_prompt_hashes"]), 1)
        self.assertEqual(len(audit["duplicate_test_hashes"]), 1)
        self.assertEqual(len(audit["near_duplicate_pairs"]), 1)
        self.assertGreater(audit["max_pairwise_ast_jaccard"], 0.95)
        self.assertEqual(len(audit["sandbox_policy_violations"]), 1)


class CLIAdaptersAndParallelRunnerTests(unittest.TestCase):
    def _single_task(self) -> TaskSpec:
        return load_tasks()[0]

    def test_claude_cli_adapter_flags_env_and_code_extraction(self) -> None:
        task = self._single_task()
        adapter = ClaudeCLIAdapter(model="claude-opus-5-5", effort="high", timeout=45.0)
        prov = adapter.describe_provenance()
        self.assertEqual(
            prov,
            {
                "model_kind": "live",
                "provider": "anthropic-claude-cli",
                "requested_model": "claude-opus-5-5",
                "transport": "claude-cli-print",
                "effort": "high",
            },
        )

        fake_proc = subprocess.CompletedProcess(
            args=[],
            returncode=0,
            stdout="Here is the implementation:\n```python\ndef solve():\n    return 42\n```\n",
            stderr="",
        )
        with patch("benchmark.cli_adapters.subprocess.run", return_value=fake_proc) as mock_run:
            code = adapter.complete(task, 0)
            self.assertEqual(code, "def solve():\n    return 42\n")
            mock_run.assert_called_once()
            called_args, called_kwargs = mock_run.call_args
            self.assertEqual(
                called_args[0],
                [
                    "/Users/gaius/.local/bin/claude",
                    "-p",
                    _user_prompt(task),
                    "--system-prompt",
                    SYSTEM_PROMPT,
                    "--model",
                    "claude-opus-5-5",
                    "--effort",
                    "high",
                    "--tools",
                    "",
                    "--no-session-persistence",
                    "--max-turns",
                    "1",
                ],
            )
            self.assertEqual(called_kwargs["env"]["CLAUDE_CODE_PRINT_BG_WAIT_CEILING_MS"], "0")
            self.assertIs(called_kwargs["stdin"], subprocess.DEVNULL)
            self.assertTrue(called_kwargs["capture_output"])
            self.assertTrue(called_kwargs["text"])
            self.assertEqual(called_kwargs["timeout"], 45.0)

        err_proc = subprocess.CompletedProcess(args=[], returncode=1, stdout="", stderr="quota")
        with patch("benchmark.cli_adapters.subprocess.run", return_value=err_proc):
            with self.assertRaises(RuntimeError):
                adapter.complete(task, 0)

        empty_proc = subprocess.CompletedProcess(args=[], returncode=0, stdout="   ", stderr="")
        with patch("benchmark.cli_adapters.subprocess.run", return_value=empty_proc):
            with self.assertRaises(RuntimeError):
                adapter.complete(task, 0)

    def test_codex_cli_adapter_outfile_fallback_and_provenance(self) -> None:
        task = self._single_task()
        adapter = CodexCLIAdapter(model="gpt-6.2-sol", timeout=60.0)
        self.assertEqual(
            adapter.describe_provenance(),
            {
                "model_kind": "live",
                "provider": "openai-codex-cli",
                "requested_model": "gpt-6.2-sol",
                "transport": "codex-cli-exec",
            },
        )

        def _fake_codex_run(cmd: list[str], **kwargs: object) -> subprocess.CompletedProcess[str]:
            out_idx = cmd.index("-o") + 1
            Path(cmd[out_idx]).write_text("```python\ndef codex_ans():\n    return 7\n```", encoding="utf-8")
            return subprocess.CompletedProcess(args=cmd, returncode=0, stdout="", stderr="")

        with patch("benchmark.cli_adapters.subprocess.run", side_effect=_fake_codex_run) as mock_run:
            code = adapter.complete(task, 0)
            self.assertEqual(code, "def codex_ans():\n    return 7\n")
            called_cmd = mock_run.call_args[0][0]
            self.assertEqual(called_cmd[:8], [
                "/Users/gaius/.local/bin/codex",
                "exec",
                "-m",
                "gpt-6.2-sol",
                "--sandbox",
                "read-only",
                "--skip-git-repo-check",
                "--ephemeral",
            ])
            self.assertEqual(called_cmd[8], "-o")
            self.assertEqual(called_cmd[10], f"{SYSTEM_PROMPT}\n\n{_user_prompt(task)}")

        stdout_fallback = subprocess.CompletedProcess(
            args=[], returncode=0, stdout="```python\nx = 99\n```", stderr=""
        )
        with patch("benchmark.cli_adapters.subprocess.run", return_value=stdout_fallback):
            self.assertEqual(adapter.complete(task, 0), "x = 99\n")

        fail_proc = subprocess.CompletedProcess(args=[], returncode=2, stdout="", stderr="failed")
        with patch("benchmark.cli_adapters.subprocess.run", return_value=fail_proc):
            with self.assertRaises(RuntimeError):
                adapter.complete(task, 0)

    def test_run_parallel_benchmark_deterministic_ordering_and_parity(self) -> None:
        tasks = load_tasks()[:4]

        class JitteredOracleAdapter:
            def complete(self, task: TaskSpec, sample_index: int) -> str:
                if sample_index == 0:
                    time.sleep(0.025)
                return task.reference_solution

        adapters = {
            "jittered-oracle": JitteredOracleAdapter(),
            "frontier-v2-checkpoint": SimulatedModelAdapter("frontier-v2-checkpoint"),
            "base-sft-v1": SimulatedModelAdapter("base-sft-v1"),
        }

        seq_summary, seq_results = run_benchmark(
            tasks, adapters, samples_per_task=2, k=2
        )
        with tempfile.TemporaryDirectory() as tmp:
            jsonl_path = Path(tmp) / "parallel_eval.jsonl"
            par_summary, par_results = run_parallel_benchmark(
                tasks,
                adapters,
                samples_per_task=2,
                k=2,
                max_workers=4,
                out_jsonl=jsonl_path,
            )
            self.assertTrue(jsonl_path.is_file())
            jsonl_lines = jsonl_path.read_text(encoding="utf-8").splitlines()
            self.assertEqual(len(jsonl_lines), len(par_results))

        self.assertEqual(
            [(r.model_id, r.task_id, r.sample_index, r.passed, r.outcome) for r in par_results],
            [(r.model_id, r.task_id, r.sample_index, r.passed, r.outcome) for r in seq_results],
        )
        for m_par, m_seq in zip(par_summary.models, seq_summary.models):
            self.assertEqual(m_par.model_id, m_seq.model_id)
            self.assertAlmostEqual(m_par.pass_at_1, m_seq.pass_at_1, places=6)
            self.assertAlmostEqual(m_par.pass_at_k, m_seq.pass_at_k, places=6)
            self.assertEqual(m_par.by_category, m_seq.by_category)
            self.assertEqual(m_par.by_difficulty, m_seq.by_difficulty)
            self.assertEqual(m_par.outcomes, m_seq.outcomes)


if __name__ == "__main__":
    unittest.main()
