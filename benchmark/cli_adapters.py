"""Zero-key subscription CLI / Ollama model adapters and concurrent benchmark runner."""
from __future__ import annotations

import dataclasses
import hashlib
import inspect
import json
import os
import shutil
import subprocess
import tempfile
import threading
import urllib.error
import urllib.request
import uuid
from collections import Counter
from concurrent.futures import ThreadPoolExecutor
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

from benchmark.runner import (
    BENCHMARK_VERSION,
    SUMMARY_SCHEMA,
    SYSTEM_PROMPT,
    TAIL,
    ModelProvider,
    OpenAICompatibleAdapter,
    SimulatedModelAdapter,
    _bucket_stats,
    _user_prompt,
    extract_python_code,
    unbiased_pass_at_k,
)
from benchmark.sandbox import DockerSandbox, execute_task_sample
from benchmark.types import (
    CATEGORIES,
    DIFFICULTIES,
    OUTCOMES,
    BenchmarkSummary,
    ModelSummary,
    TaskResult,
    TaskSpec,
)


def _sha256(text: str) -> str:
    return hashlib.sha256(text.encode("utf-8")).hexdigest()


class ClaudeCLIAdapter:
    """Subscription-backed Claude Code CLI headless adapter (`claude -p`)."""

    def __init__(
        self,
        model: str = "claude-opus-5-5",
        *,
        claude_bin: str | None = None,
        timeout: float = 120.0,
        effort: str = "medium",
        max_concurrency: int = 5,
    ) -> None:
        self.model = model
        self.claude_bin = claude_bin or shutil.which("claude") or "claude"
        self.timeout = timeout
        self.effort = effort
        self._sem = threading.Semaphore(max(1, max_concurrency))

    def describe_provenance(self) -> dict[str, Any]:
        return {
            "model_kind": "live",
            "provider": "anthropic-claude-cli",
            "requested_model": self.model,
            "transport": "claude-cli-print",
            "effort": self.effort,
        }

    def complete(self, task: TaskSpec, sample_index: int) -> str:
        cmd = [
            self.claude_bin,
            "-p",
            _user_prompt(task),
            "--system-prompt",
            SYSTEM_PROMPT,
            "--model",
            self.model,
            "--effort",
            self.effort,
            "--tools",
            "",
            "--no-session-persistence",
            "--max-turns",
            "1",
        ]
        env = {**os.environ, "CLAUDE_CODE_PRINT_BG_WAIT_CEILING_MS": "0"}
        with self._sem:
            proc = subprocess.run(
                cmd,
                env=env,
                stdin=subprocess.DEVNULL,
                capture_output=True,
                text=True,
                timeout=self.timeout,
            )
        if proc.returncode != 0:
            err = (proc.stderr or proc.stdout or "").strip()[:400]
            raise RuntimeError(f"claude CLI failed (exit {proc.returncode}): {err}")
        if not (proc.stdout or "").strip():
            raise RuntimeError("claude CLI returned empty stdout")
        return extract_python_code(proc.stdout)


class CodexCLIAdapter:
    """Subscription-backed OpenAI Codex CLI non-interactive adapter (`codex exec`)."""

    def __init__(
        self,
        model: str = "gpt-6.2-sol",
        *,
        codex_bin: str | None = None,
        timeout: float = 120.0,
        max_concurrency: int = 5,
    ) -> None:
        self.model = model
        self.codex_bin = codex_bin or shutil.which("codex") or "codex"
        self.timeout = timeout
        self._sem = threading.Semaphore(max(1, max_concurrency))

    def describe_provenance(self) -> dict[str, Any]:
        return {
            "model_kind": "live",
            "provider": "openai-codex-cli",
            "requested_model": self.model,
            "transport": "codex-cli-exec",
        }

    def complete(self, task: TaskSpec, sample_index: int) -> str:
        full_prompt = f"{SYSTEM_PROMPT}\n\n{_user_prompt(task)}"
        with tempfile.TemporaryDirectory(prefix="truemarch-codex-") as tmp_dir:
            out_file = Path(tmp_dir) / "last_msg.txt"
            cmd = [
                self.codex_bin,
                "exec",
                "-m",
                self.model,
                "--sandbox",
                "read-only",
                "--skip-git-repo-check",
                "--ephemeral",
                "-o",
                str(out_file),
                full_prompt,
            ]
            with self._sem:
                proc = subprocess.run(
                    cmd,
                    stdin=subprocess.DEVNULL,
                    capture_output=True,
                    text=True,
                    timeout=self.timeout,
                )
            file_text = out_file.read_text(encoding="utf-8") if out_file.is_file() else ""
            raw_text = file_text if file_text.strip() else (proc.stdout or "")
            if proc.returncode != 0:
                err = (proc.stderr or raw_text or "").strip()[:400]
                raise RuntimeError(f"codex CLI failed (exit {proc.returncode}): {err}")
            if not raw_text.strip():
                raise RuntimeError("codex CLI returned empty output")
            return extract_python_code(raw_text)


class OllamaAdapter(OpenAICompatibleAdapter):
    """Local Ollama adapter via native `/api/chat` (`think: false` for fast direct code generation)."""

    def __init__(
        self,
        model: str,
        *,
        base_url: str = "http://127.0.0.1:11434",
        temperature: float = 0.2,
        max_tokens: int = 4096,
        timeout: float = 120.0,
        think: bool = False,
        max_concurrency: int = 2,
    ) -> None:
        super().__init__(
            model,
            base_url=base_url,
            api_key_env="OLLAMA_API_KEY",
            api="chat",
            temperature=temperature,
            max_tokens=max_tokens,
            timeout=timeout,
        )
        self.think = think
        self._sem = threading.Semaphore(max(1, max_concurrency))

    def describe_provenance(self) -> dict[str, Any]:
        return {
            "model_kind": "live",
            "provider": "ollama-local",
            "requested_model": self.model,
            "transport": "ollama-native-chat",
            "base_url": self.base_url,
            "think": self.think,
        }

    def complete(self, task: TaskSpec, sample_index: int) -> str:
        payload = {
            "model": self.model,
            "think": self.think,
            "stream": False,
            "options": {
                "temperature": self.temperature,
                "num_predict": self.max_tokens,
            },
            "messages": [
                {"role": "system", "content": SYSTEM_PROMPT},
                {"role": "user", "content": _user_prompt(task)},
            ],
        }
        req = urllib.request.Request(
            f"{self.base_url}/api/chat",
            data=json.dumps(payload).encode("utf-8"),
            headers={"content-type": "application/json", **self._headers()},
            method="POST",
        )
        with self._sem:
            try:
                with urllib.request.urlopen(req, timeout=self.timeout) as resp:
                    data = json.loads(resp.read().decode("utf-8"))
            except urllib.error.HTTPError as exc:
                body = exc.read().decode("utf-8", "replace")[:500]
                raise RuntimeError(f"HTTP {exc.code} from {self.base_url}/api/chat: {body}") from None
        msg = data.get("message") or {}
        text = msg.get("content") or data.get("response") or ""
        return extract_python_code(text)


def _resolve_provenance(model_id: str, adapter: Any) -> dict[str, Any]:
    desc = getattr(adapter, "describe_provenance", None)
    if callable(desc):
        return dict(desc())
    if isinstance(adapter, SimulatedModelAdapter) or hasattr(adapter, "profile"):
        return {
            "model_kind": "simulated",
            "provider": "simulated",
            "requested_model": getattr(adapter, "profile", model_id),
            "transport": "in-process",
        }
    return {
        "model_kind": "live",
        "provider": type(adapter).__name__,
        "requested_model": getattr(adapter, "model", model_id),
        "transport": "custom",
    }


def _build_task_result(
    *,
    tr_fields: set[str],
    run_id: str,
    model_id: str,
    task: TaskSpec,
    sample_index: int,
    passed: bool,
    outcome: str,
    code: str,
    provenance: dict[str, Any],
    exec_fields: dict[str, Any],
) -> TaskResult:
    candidate: dict[str, Any] = {
        "run_id": run_id,
        "model_id": model_id,
        "task_id": task.task_id,
        "title": task.title,
        "category": task.category,
        "difficulty": task.difficulty,
        "sample_index": sample_index,
        "passed": passed,
        "outcome": outcome,
        "score": 1.0 if passed else 0.0,
        "generated_code": code,
        "prompt_sha256": _sha256(task.prompt),
        "code_sha256": _sha256(code),
        "recorded_at": datetime.now(timezone.utc).isoformat(timespec="milliseconds"),
        "model_provenance": provenance,
        "provenance": provenance,
        "entry_file": task.entry_file,
        "starter_files": dict(task.starter_files),
        **exec_fields,
    }
    filtered = {k: v for k, v in candidate.items() if k in tr_fields}
    return TaskResult(**filtered)


def _build_model_summary(
    *,
    ms_fields: set[str],
    model_id: str,
    tasks: list[TaskSpec],
    results: list[TaskResult],
    samples_per_task: int,
    k: int,
    provenance: dict[str, Any],
) -> ModelSummary:
    by_task: dict[str, list[TaskResult]] = {}
    for r in results:
        by_task.setdefault(r.task_id, []).append(r)

    p1: list[float] = []
    pk: list[float] = []
    for task in tasks:
        rs = by_task.get(task.task_id, [])
        n, c = len(rs), sum(r.passed for r in rs)
        p1.append(unbiased_pass_at_k(n, c, 1))
        pk.append(unbiased_pass_at_k(n, c, min(k, n)))

    cat = {c: [0, 0] for c in CATEGORIES}
    diff = {d: [0, 0] for d in DIFFICULTIES}
    matrix = {c: {d: [0, 0] for d in DIFFICULTIES} for c in CATEGORIES}
    for r in results:
        for cell in (cat[r.category], diff[r.difficulty], matrix[r.category][r.difficulty]):
            cell[0] += int(r.passed)
            cell[1] += 1
    outcomes = Counter(r.outcome for r in results)

    candidate: dict[str, Any] = {
        "model_id": model_id,
        "total_tasks": len(tasks),
        "samples_per_task": samples_per_task,
        "k": k,
        "pass_at_1": round(sum(p1) / len(p1), 6) if p1 else 0.0,
        "pass_at_k": round(sum(pk) / len(pk), 6) if pk else 0.0,
        "avg_duration_ms": round(sum(r.duration_ms for r in results) / len(results), 3) if results else 0.0,
        "by_category": {c: _bucket_stats(*v) for c, v in cat.items()},
        "by_difficulty": {d: _bucket_stats(*v) for d, v in diff.items()},
        "matrix": {c: {d: _bucket_stats(*v) for d, v in row.items()} for c, row in matrix.items()},
        "outcomes": {o: outcomes.get(o, 0) for o in OUTCOMES},
        "provenance": provenance,
        "model_provenance": provenance,
    }
    filtered = {key: val for key, val in candidate.items() if key in ms_fields}
    return ModelSummary(**filtered)


def _format_training_record(result: TaskResult, task: TaskSpec) -> dict[str, Any]:
    sig = inspect.signature(result.to_training_jsonl_record)
    params = list(sig.parameters.values())
    kwargs: dict[str, Any] = {}
    if "entry_file" in sig.parameters:
        kwargs["entry_file"] = task.entry_file
    if "starter_files" in sig.parameters:
        kwargs["starter_files"] = dict(task.starter_files)
    if params and params[0].name == "task":
        return result.to_training_jsonl_record(task, **kwargs)  # type: ignore[arg-type]
    return result.to_training_jsonl_record(task.prompt, **kwargs)


def run_parallel_benchmark(
    tasks: list[TaskSpec],
    adapters: dict[str, ModelProvider],
    *,
    samples_per_task: int = 1,
    k: int = 1,
    prefer_docker: bool = False,
    require_docker: bool = False,
    max_workers: int = 6,
    out_jsonl: Path | None = None,
) -> tuple[BenchmarkSummary, list[TaskResult]]:
    """Evaluate `(model_id, task, sample_index)` concurrently while preserving deterministic order."""
    if samples_per_task < 1:
        raise ValueError("samples_per_task must be >= 1")
    if not 1 <= k <= samples_per_task:
        raise ValueError(f"k={k} must be between 1 and samples_per_task={samples_per_task}")
    if not adapters:
        raise ValueError("at least one model adapter is required")

    seen: set[str] = set()
    for task in tasks:
        task.validate()
        if task.task_id in seen:
            raise ValueError(f"duplicate task_id {task.task_id!r}")
        seen.add(task.task_id)

    exec_params = inspect.signature(execute_task_sample).parameters
    supports_require_docker = "require_docker" in exec_params
    if require_docker and not supports_require_docker:
        if not DockerSandbox().available():
            raise RuntimeError("Docker sandbox required (require_docker=True) but unavailable")

    tr_fields = {f.name for f in dataclasses.fields(TaskResult)}
    ms_fields = {f.name for f in dataclasses.fields(ModelSummary)}
    bs_fields = {f.name for f in dataclasses.fields(BenchmarkSummary)}

    provenance_by_model = {
        model_id: _resolve_provenance(model_id, adapter)
        for model_id, adapter in adapters.items()
    }

    run_id = f"tm-{datetime.now(timezone.utc).strftime('%Y%m%dT%H%M%SZ')}-{uuid.uuid4().hex[:8]}"
    slot_map: dict[tuple[int, int, int], int] = {}
    idx = 0
    adapter_items = list(adapters.items())
    for m_idx, (_model_id, _adapter) in enumerate(adapter_items):
        for t_idx, _task in enumerate(tasks):
            for sample_index in range(samples_per_task):
                slot_map[(m_idx, t_idx, sample_index)] = idx
                idx += 1

    # Interleave across models so heterogeneous providers (e.g. CLI + local GPU) run in parallel.
    jobs: list[tuple[int, str, ModelProvider, TaskSpec, int]] = []
    for sample_index in range(samples_per_task):
        for t_idx, task in enumerate(tasks):
            for m_idx, (model_id, adapter) in enumerate(adapter_items):
                jobs.append((slot_map[(m_idx, t_idx, sample_index)], model_id, adapter, task, sample_index))

    def _run_job(job: tuple[int, str, ModelProvider, TaskSpec, int]) -> tuple[int, TaskResult]:
        slot, m_id, adapter, task_spec, s_idx = job
        try:
            code = adapter.complete(task_spec, s_idx)
        except Exception as exc:
            err_fields = {
                "duration_ms": 0.0,
                "exit_code": -1,
                "tests_run": 0,
                "tests_failed": 0,
                "sandbox_backend": "process-rlimit",
                "stdout_tail": "",
                "stderr_tail": f"model adapter error: {type(exc).__name__}: {exc}"[-TAIL:],
            }
            res = _build_task_result(
                tr_fields=tr_fields,
                run_id=run_id,
                model_id=m_id,
                task=task_spec,
                sample_index=s_idx,
                passed=False,
                outcome="runtime_error",
                code="",
                provenance=provenance_by_model[m_id],
                exec_fields=err_fields,
            )
            return slot, res

        sb_kwargs: dict[str, Any] = {}
        if "prefer_docker" in exec_params:
            sb_kwargs["prefer_docker"] = prefer_docker or require_docker
        if supports_require_docker:
            sb_kwargs["require_docker"] = require_docker

        try:
            sb = execute_task_sample(task_spec, code, **sb_kwargs)
            outcome = sb.outcome
            passed = outcome == "passed"
            exec_fields = {
                "duration_ms": sb.duration_ms,
                "exit_code": sb.exit_code,
                "tests_run": sb.tests_run,
                "tests_failed": sb.tests_failed,
                "sandbox_backend": sb.backend,
                "stdout_tail": sb.stdout[-TAIL:],
                "stderr_tail": sb.stderr[-TAIL:],
            }
        except Exception as exc:
            if require_docker:
                raise
            outcome = "runtime_error"
            passed = False
            exec_fields = {
                "duration_ms": 0.0,
                "exit_code": -1,
                "tests_run": 0,
                "tests_failed": 0,
                "sandbox_backend": "process-rlimit",
                "stdout_tail": "",
                "stderr_tail": f"sandbox execution error: {type(exc).__name__}: {exc}"[-TAIL:],
            }

        res = _build_task_result(
            tr_fields=tr_fields,
            run_id=run_id,
            model_id=m_id,
            task=task_spec,
            sample_index=s_idx,
            passed=passed,
            outcome=outcome,
            code=code,
            provenance=provenance_by_model[m_id],
            exec_fields=exec_fields,
        )
        return slot, res

    ordered_slots: list[TaskResult | None] = [None] * len(jobs)
    worker_count = max(1, int(max_workers))
    with ThreadPoolExecutor(max_workers=worker_count) as pool:
        for slot, task_res in pool.map(_run_job, jobs):
            ordered_slots[slot] = task_res

    results: list[TaskResult] = [r for r in ordered_slots if r is not None]
    task_lookup = {t.task_id: t for t in tasks}

    if out_jsonl is not None:
        jsonl_path = Path(out_jsonl)
        jsonl_path.parent.mkdir(parents=True, exist_ok=True)
        with jsonl_path.open("w", encoding="utf-8") as sink:
            for r in results:
                rec = _format_training_record(r, task_lookup[r.task_id])
                sink.write(json.dumps(rec, ensure_ascii=False, sort_keys=True) + "\n")

    per_model: dict[str, list[TaskResult]] = {}
    backends: set[str] = set()
    for r in results:
        per_model.setdefault(r.model_id, []).append(r)
        backends.add(r.sandbox_backend)

    model_summaries = [
        _build_model_summary(
            ms_fields=ms_fields,
            model_id=m_id,
            tasks=tasks,
            results=per_model.get(m_id, []),
            samples_per_task=samples_per_task,
            k=k,
            provenance=provenance_by_model[m_id],
        )
        for m_id in adapters
    ]

    summary_candidate: dict[str, Any] = {
        "schema": SUMMARY_SCHEMA,
        "run_id": run_id,
        "generated_at": datetime.now(timezone.utc).isoformat(timespec="seconds"),
        "benchmark_version": BENCHMARK_VERSION,
        "total_tasks": len(tasks),
        "sandbox_backend": "+".join(sorted(backends)) or "process-rlimit",
        "models": model_summaries,
        "samples_per_task": samples_per_task,
        "k": k,
        "require_docker": require_docker,
    }
    summary_kwargs = {key: val for key, val in summary_candidate.items() if key in bs_fields}
    summary = BenchmarkSummary(**summary_kwargs)
    return summary, results


__all__ = [
    "ClaudeCLIAdapter",
    "CodexCLIAdapter",
    "OllamaAdapter",
    "run_parallel_benchmark",
]
