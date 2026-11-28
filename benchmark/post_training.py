"""RLVR / GRPO / DPO / SFT post-training data factory for the TrueMarch benchmark."""
from __future__ import annotations

import ast
import hashlib
import json
import math
from pathlib import Path
from typing import Any

from benchmark.runner import SYSTEM_PROMPT, _user_prompt
from benchmark.types import BenchmarkSummary, TaskResult, TaskSpec

RLVR_SCHEMA = "truemarch.rlvr-grpo.v1"
DPO_SCHEMA = "truemarch.dpo-pair.v1"
SFT_SCHEMA = "truemarch.sft-gold.v1"
MANIFEST_SCHEMA = "truemarch.post-training-manifest.v1"
MAX_DPO_PAIRS_PER_TASK = 8


def _is_valid_python_ast(code: str) -> bool:
    if not code or not code.strip():
        return False
    try:
        ast.parse(code)
        return True
    except (SyntaxError, ValueError):
        return False


def compute_dense_reward(result: TaskResult) -> float:
    """Compute dense verifiable reward in [0.0, 1.0] for RLVR / GRPO / DPO."""
    if result.passed:
        return 1.0
    if result.outcome in ("syntax_error", "sandbox_violation"):
        return 0.0
    if result.tests_run > 0:
        passed_tests = max(0, int(result.tests_run) - int(result.tests_failed))
        return round(0.5 * passed_tests / int(result.tests_run), 6)
    if _is_valid_python_ast(result.generated_code):
        return 0.05
    return 0.0


def _compute_group_advantages(rewards: list[float]) -> list[float]:
    n = len(rewards)
    if n < 2:
        return [0.0] * n
    mean_r = sum(rewards) / n
    variance = sum((r - mean_r) ** 2 for r in rewards) / n
    std_r = math.sqrt(variance)
    if std_r <= 1e-9:
        return [0.0] * n
    return [round((r - mean_r) / (std_r + 1e-6), 6) for r in rewards]


def _fallback_user_prompt(result: TaskResult) -> str:
    entry_file = getattr(result, "entry_file", "solution.py")
    return f"Solve task `{result.task_id}` ({result.title}).\n\nWrite the full contents of `{entry_file}`."


def _file_sha256(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def _write_jsonl(path: Path, records: list[dict[str, Any]]) -> None:
    with path.open("w", encoding="utf-8") as fh:
        for rec in records:
            fh.write(json.dumps(rec, ensure_ascii=False) + "\n")


def export_post_training_suite(
    summary: BenchmarkSummary,
    results: list[TaskResult],
    tasks: list[TaskSpec],
    out_dir: Path,
) -> dict[str, Any]:
    """Export RLVR/GRPO rollouts, DPO preference pairs, SFT gold trajectories, and manifest."""
    target_dir = Path(out_dir)
    target_dir.mkdir(parents=True, exist_ok=True)

    task_map: dict[str, TaskSpec] = {t.task_id: t for t in tasks}
    sorted_results = sorted(
        results,
        key=lambda r: (r.task_id, r.model_id, r.sample_index),
    )

    dense_by_idx: list[float] = [compute_dense_reward(r) for r in sorted_results]

    indices_by_task: dict[str, list[int]] = {}
    for idx, res in enumerate(sorted_results):
        indices_by_task.setdefault(res.task_id, []).append(idx)

    advantage_by_idx: dict[int, float] = {}
    for _task_id, idxs in indices_by_task.items():
        group_rewards = [dense_by_idx[i] for i in idxs]
        group_advs = _compute_group_advantages(group_rewards)
        for i, adv in zip(idxs, group_advs):
            advantage_by_idx[i] = adv

    # 1. RLVR / GRPO rollouts
    rlvr_records: list[dict[str, Any]] = []
    for idx, res in enumerate(sorted_results):
        task = task_map.get(res.task_id)
        user_prompt = _user_prompt(task) if task is not None else _fallback_user_prompt(res)
        entry_file = task.entry_file if task is not None else getattr(res, "entry_file", "solution.py")
        rlvr_records.append(
            {
                "schema": RLVR_SCHEMA,
                "run_id": res.run_id,
                "task_id": res.task_id,
                "category": res.category,
                "difficulty": res.difficulty,
                "entry_file": entry_file,
                "model_id": res.model_id,
                "sample_index": res.sample_index,
                "system_prompt": SYSTEM_PROMPT,
                "user_prompt": user_prompt,
                "completion": res.generated_code,
                "binary_reward": 1.0 if res.passed else 0.0,
                "dense_reward": dense_by_idx[idx],
                "grpo_advantage": advantage_by_idx[idx],
                "passed": res.passed,
                "outcome": res.outcome,
                "tests_run": res.tests_run,
                "tests_failed": res.tests_failed,
                "sandbox_backend": res.sandbox_backend,
                "duration_ms": round(res.duration_ms, 2),
                "prompt_sha256": res.prompt_sha256,
                "completion_sha256": res.code_sha256,
            }
        )

    # 2. DPO preference pairs (top 8 per task_id by reward_margin)
    dpo_records: list[dict[str, Any]] = []
    for task_id in sorted(indices_by_task):
        idxs = indices_by_task[task_id]
        task = task_map.get(task_id)
        chosen_by_sha: dict[str, tuple[TaskResult, float]] = {}
        rejected_by_sha: dict[str, tuple[TaskResult, float]] = {}

        for i in idxs:
            res = sorted_results[i]
            dense_r = dense_by_idx[i]
            if not res.generated_code or not res.generated_code.strip():
                continue
            if res.passed:
                chosen_by_sha.setdefault(res.code_sha256, (res, dense_r))
            else:
                rejected_by_sha.setdefault(res.code_sha256, (res, dense_r))

        if not chosen_by_sha or not rejected_by_sha:
            continue

        candidate_pairs: list[tuple[tuple[float, str, str, str, str], dict[str, Any]]] = []
        for chosen_sha, (c_res, c_rew) in chosen_by_sha.items():
            user_prompt = _user_prompt(task) if task is not None else _fallback_user_prompt(c_res)
            for rejected_sha, (r_res, r_rew) in rejected_by_sha.items():
                if chosen_sha == rejected_sha:
                    continue
                margin = round(c_rew - r_rew, 6)
                feedback = (r_res.stderr_tail or r_res.stdout_tail)[-600:]
                pair_rec = {
                    "schema": DPO_SCHEMA,
                    "task_id": task_id,
                    "category": c_res.category,
                    "difficulty": c_res.difficulty,
                    "prompt": user_prompt,
                    "system_prompt": SYSTEM_PROMPT,
                    "chosen": c_res.generated_code,
                    "rejected": r_res.generated_code,
                    "chosen_model": c_res.model_id,
                    "rejected_model": r_res.model_id,
                    "chosen_reward": c_rew,
                    "rejected_reward": r_rew,
                    "reward_margin": margin,
                    "rejected_outcome": r_res.outcome,
                    "rejected_feedback": feedback,
                    "chosen_sha256": chosen_sha,
                    "rejected_sha256": rejected_sha,
                }
                sort_key = (-margin, c_res.model_id, r_res.model_id, chosen_sha, rejected_sha)
                candidate_pairs.append((sort_key, pair_rec))

        candidate_pairs.sort(key=lambda item: item[0])
        dpo_records.extend(rec for _key, rec in candidate_pairs[:MAX_DPO_PAIRS_PER_TASK])

    # 3. SFT gold trajectories (deduplicated by (task_id, code_sha256), AST-validated)
    sft_records: list[dict[str, Any]] = []
    seen_sft: set[tuple[str, str]] = set()
    for res in sorted_results:
        if not res.passed:
            continue
        if not _is_valid_python_ast(res.generated_code):
            continue
        dedup_key = (res.task_id, res.code_sha256)
        if dedup_key in seen_sft:
            continue
        seen_sft.add(dedup_key)

        task = task_map.get(res.task_id)
        user_prompt = _user_prompt(task) if task is not None else _fallback_user_prompt(res)
        code_norm = res.generated_code if res.generated_code.endswith("\n") else res.generated_code + "\n"
        sft_records.append(
            {
                "schema": SFT_SCHEMA,
                "task_id": res.task_id,
                "category": res.category,
                "difficulty": res.difficulty,
                "model_id": res.model_id,
                "sandbox_backend": res.sandbox_backend,
                "messages": [
                    {"role": "system", "content": SYSTEM_PROMPT},
                    {"role": "user", "content": user_prompt},
                    {"role": "assistant", "content": f"```python\n{code_norm}```"},
                ],
                "completion_sha256": res.code_sha256,
            }
        )

    rlvr_path = target_dir / "rlvr_grpo_rollouts.jsonl"
    dpo_path = target_dir / "dpo_preference_pairs.jsonl"
    sft_path = target_dir / "sft_gold_trajectories.jsonl"
    manifest_path = target_dir / "post_training_manifest.json"

    _write_jsonl(rlvr_path, rlvr_records)
    _write_jsonl(dpo_path, dpo_records)
    _write_jsonl(sft_path, sft_records)

    # Per-model dense reward & binary pass rate breakdown
    model_buckets: dict[str, list[tuple[float, bool]]] = {}
    for idx, res in enumerate(sorted_results):
        model_buckets.setdefault(res.model_id, []).append((dense_by_idx[idx], res.passed))
    for m in summary.models:
        model_buckets.setdefault(m.model_id, [])

    per_model: dict[str, dict[str, Any]] = {}
    for model_id, entries in model_buckets.items():
        if entries:
            avg_dense = round(sum(d for d, _p in entries) / len(entries), 6)
            bin_rate = round(sum(1 for _d, p in entries if p) / len(entries), 6)
        else:
            avg_dense = 0.0
            bin_rate = 0.0
        per_model[model_id] = {
            "rollout_count": len(entries),
            "avg_dense_reward": avg_dense,
            "binary_pass_rate": bin_rate,
        }

    manifest_data: dict[str, Any] = {
        "schema": MANIFEST_SCHEMA,
        "run_id": summary.run_id,
        "generated_at": summary.generated_at,
        "rlvr_rollout_count": len(rlvr_records),
        "dpo_pair_count": len(dpo_records),
        "dpo_tasks_covered": len({r["task_id"] for r in dpo_records}),
        "sft_gold_count": len(sft_records),
        "sft_tasks_covered": len({r["task_id"] for r in sft_records}),
        "per_model": per_model,
        "models": per_model,
        "artifacts": {
            "rlvr_grpo_rollouts": {
                "path": str(rlvr_path),
                "sha256": _file_sha256(rlvr_path),
                "bytes": rlvr_path.stat().st_size,
            },
            "dpo_preference_pairs": {
                "path": str(dpo_path),
                "sha256": _file_sha256(dpo_path),
                "bytes": dpo_path.stat().st_size,
            },
            "sft_gold_trajectories": {
                "path": str(sft_path),
                "sha256": _file_sha256(sft_path),
                "bytes": sft_path.stat().st_size,
            },
        },
    }
    manifest_path.write_text(
        json.dumps(manifest_data, indent=2, ensure_ascii=False) + "\n",
        encoding="utf-8",
    )

    return {
        **manifest_data,
        "paths": {
            "rlvr_jsonl": rlvr_path,
            "dpo_jsonl": dpo_path,
            "sft_jsonl": sft_path,
            "post_training_manifest": manifest_path,
        },
    }


__all__ = [
    "DPO_SCHEMA",
    "MANIFEST_SCHEMA",
    "RLVR_SCHEMA",
    "SFT_SCHEMA",
    "compute_dense_reward",
    "export_post_training_suite",
]
