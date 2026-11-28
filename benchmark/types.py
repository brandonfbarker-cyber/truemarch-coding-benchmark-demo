"""Shared immutable data contracts for the TrueMarch AI Coding Benchmark Pipeline."""
from __future__ import annotations

from dataclasses import asdict, dataclass, field
from typing import Any

CATEGORIES = ("algorithms", "bug_fixing", "software_engineering")
DIFFICULTIES = ("easy", "medium", "hard")
OUTCOMES = (
    "passed",
    "assertion_failed",
    "syntax_error",
    "runtime_error",
    "timeout",
    "sandbox_violation",
)


@dataclass(frozen=True)
class TaskSpec:
    task_id: str
    title: str
    category: str          # one of CATEGORIES
    difficulty: str        # one of DIFFICULTIES
    prompt: str            # exact prompt sent to the model under evaluation
    entry_file: str        # relative filename the model's code writes/patches, e.g. "solution.py"
    starter_files: dict[str, str]   # relative path -> initial file contents placed in workspace
    test_code: str         # deterministic Python unittest/assert script run as `test_harness.py`
    reference_solution: str         # canonical passing implementation of `entry_file`
    buggy_baseline: str             # realistic failing model completion for negative-control & simulated grading
    timeout_sec: float = 4.0
    memory_mb: int = 256
    tags: tuple[str, ...] = ()

    def validate(self) -> None:
        if not self.task_id or "/" in self.task_id or ".." in self.task_id:
            raise ValueError(f"Invalid task_id: {self.task_id!r}")
        if self.category not in CATEGORIES:
            raise ValueError(f"{self.task_id}: category {self.category!r} not in {CATEGORIES}")
        if self.difficulty not in DIFFICULTIES:
            raise ValueError(f"{self.task_id}: difficulty {self.difficulty!r} not in {DIFFICULTIES}")
        if not self.entry_file or self.entry_file.startswith("/") or ".." in self.entry_file:
            raise ValueError(f"{self.task_id}: unsafe entry_file {self.entry_file!r}")
        if not self.prompt.strip() or not self.test_code.strip() or not self.reference_solution.strip():
            raise ValueError(f"{self.task_id}: prompt, test_code, and reference_solution must be non-empty")

    def to_dict(self) -> dict[str, Any]:
        d = asdict(self)
        d["tags"] = list(self.tags)
        return d


@dataclass(frozen=True)
class TaskResult:
    run_id: str
    model_id: str
    task_id: str
    title: str
    category: str
    difficulty: str
    sample_index: int
    passed: bool
    outcome: str           # one of OUTCOMES
    score: float           # 1.0 if passed else 0.0
    duration_ms: float
    exit_code: int
    tests_run: int
    tests_failed: int
    sandbox_backend: str   # "docker-isolated" or "process-rlimit"
    stdout_tail: str
    stderr_tail: str
    generated_code: str
    prompt_sha256: str
    code_sha256: str
    recorded_at: str

    def to_training_jsonl_record(self, prompt: str) -> dict[str, Any]:
        """Clean, self-contained RLVR / SFT training & evaluation record."""
        return {
            "schema": "truemarch.eval-record.v1",
            "run_id": self.run_id,
            "recorded_at": self.recorded_at,
            "model_id": self.model_id,
            "task_id": self.task_id,
            "title": self.title,
            "category": self.category,
            "difficulty": self.difficulty,
            "sample_index": self.sample_index,
            "prompt": prompt,
            "prompt_sha256": self.prompt_sha256,
            "completion": self.generated_code,
            "completion_sha256": self.code_sha256,
            "reward": 1.0 if self.passed else 0.0,
            "passed": self.passed,
            "outcome": self.outcome,
            "tests_run": self.tests_run,
            "tests_failed": self.tests_failed,
            "duration_ms": round(self.duration_ms, 2),
            "exit_code": self.exit_code,
            "sandbox_backend": self.sandbox_backend,
            "feedback": (self.stderr_tail or self.stdout_tail)[-600:],
        }


@dataclass(frozen=True)
class ModelSummary:
    model_id: str
    total_tasks: int
    samples_per_task: int
    pass_at_1: float                       # 0.0 .. 1.0
    pass_at_k: float                       # unbiased estimator 0.0 .. 1.0
    avg_duration_ms: float
    by_category: dict[str, dict[str, Any]]     # category -> {"passed": int, "total": int, "rate": float}
    by_difficulty: dict[str, dict[str, Any]]   # difficulty -> {"passed": int, "total": int, "rate": float}
    matrix: dict[str, dict[str, dict[str, Any]]]  # category -> difficulty -> {"passed": int, "total": int, "rate": float}
    outcomes: dict[str, int] = field(default_factory=dict)

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


@dataclass(frozen=True)
class BenchmarkSummary:
    schema: str
    run_id: str
    generated_at: str
    benchmark_version: str
    total_tasks: int
    sandbox_backend: str
    models: list[ModelSummary]

    def to_dict(self) -> dict[str, Any]:
        return {
            "schema": self.schema,
            "run_id": self.run_id,
            "generated_at": self.generated_at,
            "benchmark_version": self.benchmark_version,
            "total_tasks": self.total_tasks,
            "sandbox_backend": self.sandbox_backend,
            "models": [m.to_dict() for m in self.models],
        }
