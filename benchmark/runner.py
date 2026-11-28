"""Model adapters, pass@k math, and the benchmark orchestration loop."""
from __future__ import annotations

import hashlib
import json
import os
import re
import urllib.error
import urllib.request
import uuid
from collections import Counter
from datetime import datetime, timezone
from math import comb
from pathlib import Path
from typing import Any, Protocol, runtime_checkable

from benchmark.sandbox import execute_task_sample
from benchmark.types import (
    CATEGORIES,
    DIFFICULTIES,
    OUTCOMES,
    BenchmarkSummary,
    ModelSummary,
    TaskResult,
    TaskSpec,
)

BENCHMARK_VERSION = "1.0.0"
SUMMARY_SCHEMA = "truemarch.benchmark-summary.v1"
TAIL = 2000

SYSTEM_PROMPT = (
    "You are an expert Python engineer. Reply with the complete contents of the requested "
    "file in a single ```python fenced code block. Use only the Python standard library."
)


# --------------------------------------------------------------------------- math

def unbiased_pass_at_k(n: int, c: int, k: int) -> float:
    """Chen et al. (2021) unbiased pass@k estimator: 1 - C(n-c, k) / C(n, k)."""
    if n <= 0 or k <= 0 or k > n or c < 0 or c > n:
        raise ValueError(f"invalid pass@k inputs n={n} c={c} k={k}")
    if n - c < k:
        return 1.0
    return 1.0 - comb(n - c, k) / comb(n, k)


# --------------------------------------------------------------------------- adapters

@runtime_checkable
class ModelProvider(Protocol):
    def complete(self, task: TaskSpec, sample_index: int) -> str: ...


_FENCE = re.compile(r"```[ \t]*([A-Za-z0-9_+-]*)[^\n]*\n(.*?)```", re.DOTALL)


def extract_python_code(text: str) -> str:
    """Pull the Python source out of a model reply (fenced block preferred)."""
    blocks = _FENCE.findall(text or "")
    if blocks:
        python = [body for lang, body in blocks if lang.lower() in ("python", "py", "python3")]
        chosen = python or [body for lang, body in blocks if not lang]
        chosen = chosen or [body for _lang, body in blocks]
        return max(chosen, key=len).strip("\n") + "\n"
    return (text or "").strip("\n") + "\n"


def _user_prompt(task: TaskSpec) -> str:
    starters = "".join(
        f"\n\n--- {path} ---\n{content}" for path, content in sorted(task.starter_files.items())
    )
    return f"{task.prompt}\n\nWrite the full contents of `{task.entry_file}`.{starters}"


def _post_json(url: str, payload: dict[str, Any], headers: dict[str, str], timeout: float) -> dict[str, Any]:
    req = urllib.request.Request(
        url, data=json.dumps(payload).encode("utf-8"),
        headers={"content-type": "application/json", **headers}, method="POST",
    )
    try:
        with urllib.request.urlopen(req, timeout=timeout) as resp:
            return json.loads(resp.read().decode("utf-8"))
    except urllib.error.HTTPError as exc:
        body = exc.read().decode("utf-8", "replace")[:500]
        raise RuntimeError(f"HTTP {exc.code} from {url}: {body}") from None


class OpenAICompatibleAdapter:
    """OpenAI, vLLM, SGLang, or any `/v1/chat/completions` or `/v1/responses` server."""

    def __init__(self, model: str, *, base_url: str = "https://api.openai.com",
                 api_key_env: str = "OPENAI_API_KEY", api: str = "chat",
                 temperature: float = 0.2, max_tokens: int = 4096, timeout: float = 120.0) -> None:
        if api not in ("chat", "responses"):
            raise ValueError("api must be 'chat' or 'responses'")
        self.model, self.base_url, self.api_key_env = model, base_url.rstrip("/"), api_key_env
        self.api, self.temperature, self.max_tokens, self.timeout = api, temperature, max_tokens, timeout

    def _headers(self) -> dict[str, str]:
        key = os.environ.get(self.api_key_env, "")
        return {"authorization": f"Bearer {key}"} if key else {}

    def complete(self, task: TaskSpec, sample_index: int) -> str:
        if self.api == "chat":
            payload = {
                "model": self.model, "temperature": self.temperature, "max_tokens": self.max_tokens,
                "messages": [{"role": "system", "content": SYSTEM_PROMPT},
                             {"role": "user", "content": _user_prompt(task)}],
            }
            data = _post_json(f"{self.base_url}/v1/chat/completions", payload, self._headers(), self.timeout)
            text = data["choices"][0]["message"].get("content") or ""
        else:
            payload = {"model": self.model, "instructions": SYSTEM_PROMPT, "input": _user_prompt(task),
                       "max_output_tokens": self.max_tokens}
            data = _post_json(f"{self.base_url}/v1/responses", payload, self._headers(), self.timeout)
            text = data.get("output_text") or "".join(
                part.get("text", "")
                for item in data.get("output", []) if item.get("type") == "message"
                for part in item.get("content", []) if part.get("type") in ("output_text", "text")
            )
        return extract_python_code(text)


class AnthropicMessagesAdapter:
    """Anthropic Messages API (`/v1/messages`)."""

    def __init__(self, model: str, *, base_url: str = "https://api.anthropic.com",
                 api_key_env: str = "ANTHROPIC_API_KEY", max_tokens: int = 4096,
                 temperature: float = 0.2, timeout: float = 120.0,
                 anthropic_version: str = "2023-06-01") -> None:
        self.model, self.base_url, self.api_key_env = model, base_url.rstrip("/"), api_key_env
        self.max_tokens, self.temperature, self.timeout = max_tokens, temperature, timeout
        self.anthropic_version = anthropic_version

    def complete(self, task: TaskSpec, sample_index: int) -> str:
        headers = {"anthropic-version": self.anthropic_version}
        key = os.environ.get(self.api_key_env, "")
        if key:
            headers["x-api-key"] = key
        payload = {
            "model": self.model, "max_tokens": self.max_tokens, "temperature": self.temperature,
            "system": SYSTEM_PROMPT,
            "messages": [{"role": "user", "content": _user_prompt(task)}],
        }
        data = _post_json(f"{self.base_url}/v1/messages", payload, headers, self.timeout)
        text = "".join(b.get("text", "") for b in data.get("content", []) if b.get("type") == "text")
        return extract_python_code(text)


SIMULATED_PROFILES = {
    # difficulty -> percent of tasks passed (deterministic by task_id hash)
    "reference-oracle": {"easy": 100, "medium": 100, "hard": 100},
    "frontier-v2-checkpoint": {"easy": 100, "medium": 75, "hard": 50},
    "base-sft-v1": {"easy": 75, "medium": 25, "hard": 0},
}

_SYNTAX_VARIANT = "def solution(:\n    return None\n"
_RUNTIME_VARIANT = "raise RuntimeError('simulated model crashed while importing')\n"


def _bucket(*parts: str) -> int:
    return int(hashlib.sha256("|".join(parts).encode()).hexdigest()[:8], 16) % 100


class SimulatedModelAdapter:
    """Deterministic offline profiles for zero-key, sub-3-second benchmark runs."""

    def __init__(self, profile: str) -> None:
        if profile not in SIMULATED_PROFILES:
            raise ValueError(f"unknown profile {profile!r}; choose from {sorted(SIMULATED_PROFILES)}")
        self.profile = profile

    def complete(self, task: TaskSpec, sample_index: int) -> str:
        rate = SIMULATED_PROFILES[self.profile][task.difficulty]
        key = (self.profile, task.task_id) if sample_index == 0 else (self.profile, task.task_id, str(sample_index))
        if _bucket(*key) < rate:
            return task.reference_solution
        if self.profile == "base-sft-v1":
            variant = _bucket("variant", task.task_id, str(sample_index)) % 4
            if variant == 1:
                return _SYNTAX_VARIANT
            if variant == 2:
                return _RUNTIME_VARIANT
        return task.buggy_baseline or _SYNTAX_VARIANT


# --------------------------------------------------------------------------- orchestration

def _sha256(text: str) -> str:
    return hashlib.sha256(text.encode("utf-8")).hexdigest()


def _bucket_stats(passed: int, total: int) -> dict[str, Any]:
    return {"passed": passed, "total": total, "rate": round(passed / total, 4) if total else 0.0}


def _summarize(model_id: str, tasks: list[TaskSpec], results: list[TaskResult],
               samples_per_task: int, k: int) -> ModelSummary:
    by_task: dict[str, list[TaskResult]] = {}
    for r in results:
        by_task.setdefault(r.task_id, []).append(r)
    p1, pk = [], []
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
    return ModelSummary(
        model_id=model_id,
        total_tasks=len(tasks),
        samples_per_task=samples_per_task,
        pass_at_1=round(sum(p1) / len(p1), 6) if p1 else 0.0,
        pass_at_k=round(sum(pk) / len(pk), 6) if pk else 0.0,
        avg_duration_ms=round(sum(r.duration_ms for r in results) / len(results), 3) if results else 0.0,
        by_category={c: _bucket_stats(*v) for c, v in cat.items()},
        by_difficulty={d: _bucket_stats(*v) for d, v in diff.items()},
        matrix={c: {d: _bucket_stats(*v) for d, v in row.items()} for c, row in matrix.items()},
        outcomes={o: outcomes.get(o, 0) for o in OUTCOMES},
    )


def run_benchmark(
    tasks: list[TaskSpec],
    adapters: dict[str, ModelProvider],
    *,
    samples_per_task: int = 1,
    k: int = 1,
    prefer_docker: bool = False,
    out_jsonl: Path | None = None,
) -> tuple[BenchmarkSummary, list[TaskResult]]:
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

    run_id = f"tm-{datetime.now(timezone.utc).strftime('%Y%m%dT%H%M%SZ')}-{uuid.uuid4().hex[:8]}"
    results: list[TaskResult] = []
    per_model: dict[str, list[TaskResult]] = {}
    backends: set[str] = set()

    sink = None
    if out_jsonl is not None:
        out_jsonl = Path(out_jsonl)
        out_jsonl.parent.mkdir(parents=True, exist_ok=True)
        sink = out_jsonl.open("w", encoding="utf-8")
    try:
        for model_id, adapter in adapters.items():
            for task in tasks:
                for sample_index in range(samples_per_task):
                    try:
                        code = adapter.complete(task, sample_index)
                        sb = execute_task_sample(task, code, prefer_docker=prefer_docker)
                        outcome, passed = sb.outcome, sb.outcome == "passed"
                        fields = dict(duration_ms=sb.duration_ms, exit_code=sb.exit_code,
                                      tests_run=sb.tests_run, tests_failed=sb.tests_failed,
                                      sandbox_backend=sb.backend, stdout_tail=sb.stdout[-TAIL:],
                                      stderr_tail=sb.stderr[-TAIL:])
                    except Exception as exc:  # adapter/network failure must not abort the run
                        code, outcome, passed = "", "runtime_error", False
                        fields = dict(duration_ms=0.0, exit_code=-1, tests_run=0, tests_failed=0,
                                      sandbox_backend="process-rlimit", stdout_tail="",
                                      stderr_tail=f"model adapter error: {type(exc).__name__}: {exc}"[-TAIL:])
                    backends.add(fields["sandbox_backend"])
                    result = TaskResult(
                        run_id=run_id, model_id=model_id, task_id=task.task_id, title=task.title,
                        category=task.category, difficulty=task.difficulty, sample_index=sample_index,
                        passed=passed, outcome=outcome, score=1.0 if passed else 0.0,
                        generated_code=code, prompt_sha256=_sha256(task.prompt),
                        code_sha256=_sha256(code),
                        recorded_at=datetime.now(timezone.utc).isoformat(timespec="milliseconds"),
                        **fields,
                    )
                    results.append(result)
                    per_model.setdefault(model_id, []).append(result)
                    if sink:
                        sink.write(json.dumps(result.to_training_jsonl_record(task.prompt),
                                              ensure_ascii=False, sort_keys=True) + "\n")
    finally:
        if sink:
            sink.close()

    summary = BenchmarkSummary(
        schema=SUMMARY_SCHEMA,
        run_id=run_id,
        generated_at=datetime.now(timezone.utc).isoformat(timespec="seconds"),
        benchmark_version=BENCHMARK_VERSION,
        total_tasks=len(tasks),
        sandbox_backend="+".join(sorted(backends)) or "process-rlimit",
        models=[_summarize(m, tasks, per_model.get(m, []), samples_per_task, k) for m in adapters],
    )
    return summary, results


__all__ = [
    "AnthropicMessagesAdapter",
    "ModelProvider",
    "OpenAICompatibleAdapter",
    "SIMULATED_PROFILES",
    "SimulatedModelAdapter",
    "extract_python_code",
    "run_benchmark",
    "unbiased_pass_at_k",
]
