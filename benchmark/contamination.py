"""Anti-contamination and structural AST clone auditor for the TrueMarch task catalog."""
from __future__ import annotations

import ast
import builtins
import hashlib
import json
from pathlib import Path
from typing import Any

from benchmark.sandbox import check_forbidden_patterns
from benchmark.types import CATEGORIES, DIFFICULTIES, TaskSpec

CONTAMINATION_SCHEMA = "truemarch.contamination-audit.v1"
NEAR_DUPLICATE_JACCARD_THRESHOLD = 0.85
SHINGLE_SIZE = 4
_BUILTIN_NAMES = frozenset(dir(builtins))


def _sha256(text: str) -> str:
    return hashlib.sha256(text.encode("utf-8")).hexdigest()


def _normalize_prompt(prompt: str) -> str:
    return " ".join(prompt.strip().lower().split())


def _strip_docstrings(node: ast.AST) -> None:
    for child in ast.walk(node):
        if isinstance(child, (ast.Module, ast.FunctionDef, ast.AsyncFunctionDef, ast.ClassDef)):
            if (
                child.body
                and isinstance(child.body[0], ast.Expr)
                and isinstance(child.body[0].value, ast.Constant)
                and isinstance(child.body[0].value.value, str)
            ):
                child.body = child.body[1:] or [ast.Pass()]


class _CanonicalASTTokenizer(ast.NodeVisitor):
    """Emit structural AST tokens with canonicalized local/function/parameter names."""

    def __init__(self) -> None:
        self.tokens: list[str] = []
        self._name_map: dict[str, str] = {}

    def _canon(self, ident: str, prefix: str = "id") -> str:
        if ident in _BUILTIN_NAMES or ident == "self" or ident == "cls":
            return f"builtin:{ident}"
        mapped = self._name_map.get(ident)
        if mapped is None:
            mapped = f"{prefix}_{len(self._name_map)}"
            self._name_map[ident] = mapped
        return mapped

    def generic_visit(self, node: ast.AST) -> None:
        cls_name = type(node).__name__
        if isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef)):
            fn_tok = self._canon(node.name, "fn")
            self.tokens.append(f"{cls_name}:{fn_tok}:args={len(node.args.args)}")
        elif isinstance(node, ast.ClassDef):
            cls_tok = self._canon(node.name, "cls")
            self.tokens.append(f"ClassDef:{cls_tok}")
        elif isinstance(node, ast.arg):
            arg_tok = self._canon(node.arg, "arg")
            self.tokens.append(f"arg:{arg_tok}")
        elif isinstance(node, ast.Name):
            id_tok = self._canon(node.id, "var")
            self.tokens.append(f"Name:{id_tok}:{type(node.ctx).__name__}")
        elif isinstance(node, ast.Attribute):
            self.tokens.append(f"Attr:{node.attr}")
        elif isinstance(node, ast.Constant):
            val_type = type(node.value).__name__
            val_repr = repr(node.value) if isinstance(node.value, (int, float, bool, type(None))) else val_type
            self.tokens.append(f"Const:{val_type}:{val_repr}")
        elif isinstance(node, (ast.Import, ast.ImportFrom)):
            mod = getattr(node, "module", "") or ""
            names = ",".join(sorted(a.name for a in node.names))
            self.tokens.append(f"{cls_name}:{mod}:{names}")
        else:
            self.tokens.append(cls_name)
        super().generic_visit(node)


def _extract_ast_shingles(code: str, k: int = SHINGLE_SIZE) -> set[tuple[str, ...]]:
    tree = ast.parse(code)
    _strip_docstrings(tree)
    tokenizer = _CanonicalASTTokenizer()
    tokenizer.visit(tree)
    seq = tokenizer.tokens
    if not seq:
        return set()
    if len(seq) < k:
        return {tuple(seq)}
    return {tuple(seq[i : i + k]) for i in range(len(seq) - k + 1)}


def _jaccard(a: set[tuple[str, ...]], b: set[tuple[str, ...]]) -> float:
    if not a and not b:
        return 0.0
    union = len(a | b)
    return (len(a & b) / union) if union else 0.0


def _count_test_assertions(test_code: str) -> int:
    try:
        tree = ast.parse(test_code)
    except (SyntaxError, ValueError):
        return 0
    count = 0
    for node in ast.walk(tree):
        if isinstance(node, ast.Assert):
            count += 1
        elif isinstance(node, ast.Call):
            func = node.func
            if isinstance(func, ast.Attribute) and func.attr.startswith("assert"):
                count += 1
            elif isinstance(func, ast.Name) and func.id.startswith("assert"):
                count += 1
    return count


def audit_task_catalog(tasks: list[TaskSpec]) -> dict[str, Any]:
    """Audit a TaskSpec catalog for duplicate hashes, AST clones, and sandbox violations."""
    seen_ids: set[str] = set()
    duplicate_ids: list[str] = []
    for task in tasks:
        if task.task_id in seen_ids and task.task_id not in duplicate_ids:
            duplicate_ids.append(task.task_id)
        seen_ids.add(task.task_id)

    prompt_buckets: dict[str, list[str]] = {}
    test_buckets: dict[str, list[str]] = {}
    sandbox_violations: list[dict[str, Any]] = []
    shingles_by_idx: list[set[tuple[str, ...]]] = []
    assertion_counts: list[int] = []
    fingerprints: list[dict[str, Any]] = []

    by_category: dict[str, int] = {c: 0 for c in CATEGORIES}
    by_difficulty: dict[str, int] = {d: 0 for d in DIFFICULTIES}

    for task in tasks:
        if task.category in by_category:
            by_category[task.category] += 1
        if task.difficulty in by_difficulty:
            by_difficulty[task.difficulty] += 1

        norm_prompt_hash = _sha256(_normalize_prompt(task.prompt))
        norm_test_hash = _sha256(task.test_code.strip())
        ref_hash = _sha256(task.reference_solution.strip())

        prompt_buckets.setdefault(norm_prompt_hash, []).append(task.task_id)
        test_buckets.setdefault(norm_test_hash, []).append(task.task_id)

        try:
            shingles_by_idx.append(_extract_ast_shingles(task.reference_solution))
        except (SyntaxError, ValueError) as exc:
            shingles_by_idx.append(set())
            sandbox_violations.append(
                {
                    "task_id": task.task_id,
                    "file": f"reference:{task.entry_file}",
                    "reasons": [f"SyntaxError: {exc}"],
                }
            )
        else:
            reasons = check_forbidden_patterns(task.reference_solution)
            if reasons:
                sandbox_violations.append(
                    {
                        "task_id": task.task_id,
                        "file": f"reference:{task.entry_file}",
                        "reasons": reasons,
                    }
                )

        for rel_path, content in sorted(task.starter_files.items()):
            if not rel_path.endswith(".py"):
                continue
            try:
                starter_reasons = check_forbidden_patterns(content)
            except (SyntaxError, ValueError) as exc:
                sandbox_violations.append(
                    {
                        "task_id": task.task_id,
                        "file": f"starter:{rel_path}",
                        "reasons": [f"SyntaxError: {exc}"],
                    }
                )
            else:
                if starter_reasons:
                    sandbox_violations.append(
                        {
                            "task_id": task.task_id,
                            "file": f"starter:{rel_path}",
                            "reasons": starter_reasons,
                        }
                    )

        assertions = _count_test_assertions(task.test_code)
        assertion_counts.append(assertions)
        fingerprints.append(
            {
                "task_id": task.task_id,
                "category": task.category,
                "difficulty": task.difficulty,
                "prompt_sha256": norm_prompt_hash,
                "test_sha256": norm_test_hash,
                "reference_sha256": ref_hash,
                "test_assertions": assertions,
            }
        )

    duplicate_prompt_hashes: list[list[str]] = []
    for ids in prompt_buckets.values():
        if len(ids) > 1:
            for i in range(len(ids)):
                for j in range(i + 1, len(ids)):
                    duplicate_prompt_hashes.append([ids[i], ids[j]])

    duplicate_test_hashes: list[list[str]] = []
    for ids in test_buckets.values():
        if len(ids) > 1:
            for i in range(len(ids)):
                for j in range(i + 1, len(ids)):
                    duplicate_test_hashes.append([ids[i], ids[j]])

    max_jaccard = 0.0
    near_duplicate_pairs: list[dict[str, Any]] = []
    for i in range(len(tasks)):
        for j in range(i + 1, len(tasks)):
            sim = _jaccard(shingles_by_idx[i], shingles_by_idx[j])
            if sim > max_jaccard:
                max_jaccard = sim
            if sim > NEAR_DUPLICATE_JACCARD_THRESHOLD:
                near_duplicate_pairs.append(
                    {
                        "task_a": tasks[i].task_id,
                        "task_b": tasks[j].task_id,
                        "ast_jaccard": round(sim, 6),
                    }
                )

    avg_assertions = (
        round(sum(assertion_counts) / len(assertion_counts), 4)
        if assertion_counts
        else 0.0
    )
    ordered_fps = sorted(fingerprints, key=lambda item: (item["task_id"], item["reference_sha256"]))
    suite_manifest_sha256 = _sha256(json.dumps(ordered_fps, sort_keys=True))

    is_clean = not (
        duplicate_ids
        or duplicate_prompt_hashes
        or duplicate_test_hashes
        or near_duplicate_pairs
        or sandbox_violations
    )

    return {
        "schema": CONTAMINATION_SCHEMA,
        "clean": is_clean,
        "total_tasks": len(tasks),
        "by_category": by_category,
        "by_difficulty": by_difficulty,
        "duplicate_task_ids": duplicate_ids,
        "duplicate_prompt_hashes": duplicate_prompt_hashes,
        "duplicate_test_hashes": duplicate_test_hashes,
        "near_duplicate_pairs": near_duplicate_pairs,
        "sandbox_policy_violations": sandbox_violations,
        "max_pairwise_ast_jaccard": round(max_jaccard, 6),
        "avg_test_assertions_per_task": avg_assertions,
        "suite_manifest_sha256": suite_manifest_sha256,
        "task_fingerprints": ordered_fps,
    }


def write_contamination_audit(tasks: list[TaskSpec], out_path: Path) -> dict[str, Any]:
    """Run contamination audit on `tasks`, write JSON to `out_path`, and return the report."""
    report = audit_task_catalog(tasks)
    target = Path(out_path)
    target.parent.mkdir(parents=True, exist_ok=True)
    target.write_text(json.dumps(report, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
    return report


__all__ = [
    "CONTAMINATION_SCHEMA",
    "NEAR_DUPLICATE_JACCARD_THRESHOLD",
    "audit_task_catalog",
    "write_contamination_audit",
]
