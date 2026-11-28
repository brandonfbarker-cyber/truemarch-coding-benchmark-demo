"""Unified CLI entrypoint for the TrueMarch AI Coding & SWE Benchmark Pipeline."""
from __future__ import annotations

import argparse
import json
import os
from pathlib import Path
import sys

from benchmark.types import CATEGORIES, DIFFICULTIES


def build_adapters(model_names: list[str], *, timeout: float = 120.0):
    from benchmark.cli_adapters import ClaudeCLIAdapter, CodexCLIAdapter, OllamaAdapter
    from benchmark.runner import (
        AnthropicMessagesAdapter,
        OpenAICompatibleAdapter,
        SIMULATED_PROFILES,
        SimulatedModelAdapter,
    )

    adapters = {}
    for raw in model_names:
        spec = raw.strip()
        if not spec:
            continue
        if spec in SIMULATED_PROFILES:
            adapters[spec] = SimulatedModelAdapter(spec)
        elif spec.startswith("claude-cli:"):
            model_id = spec.split(":", 1)[1]
            effort = os.environ.get("TRUEMARCH_CLAUDE_EFFORT", "medium")
            adapters[spec] = ClaudeCLIAdapter(model=model_id, timeout=timeout, effort=effort)
        elif spec.startswith("codex-cli:"):
            model_id = spec.split(":", 1)[1]
            adapters[spec] = CodexCLIAdapter(model=model_id, timeout=timeout)
        elif spec.startswith("ollama:"):
            model_id = spec.split(":", 1)[1]
            base_url = os.environ.get("OLLAMA_BASE_URL", "http://127.0.0.1:11434").rstrip("/").removesuffix("/v1")
            max_tokens = int(os.environ.get("TRUEMARCH_OLLAMA_MAX_TOKENS", "4096"))
            adapters[spec] = OllamaAdapter(model=model_id, base_url=base_url, max_tokens=max_tokens, timeout=timeout)
        elif spec.startswith("openai:"):
            model_id = spec.split(":", 1)[1]
            base_url = os.environ.get("OPENAI_BASE_URL", "https://api.openai.com").rstrip("/").removesuffix("/v1")
            adapters[spec] = OpenAICompatibleAdapter(
                model=model_id, base_url=base_url, api_key_env="OPENAI_API_KEY", timeout=timeout
            )
        elif spec.startswith("vllm:"):
            model_id = spec.split(":", 1)[1]
            base_url = os.environ.get("VLLM_BASE_URL", "http://127.0.0.1:8000").rstrip("/").removesuffix("/v1")
            adapters[spec] = OpenAICompatibleAdapter(
                model=model_id, base_url=base_url, api_key_env="VLLM_API_KEY", timeout=timeout
            )
        elif spec.startswith("anthropic:"):
            model_id = spec.split(":", 1)[1]
            base_url = os.environ.get("ANTHROPIC_BASE_URL", "https://api.anthropic.com").rstrip("/").removesuffix("/v1")
            adapters[spec] = AnthropicMessagesAdapter(
                model=model_id, base_url=base_url, api_key_env="ANTHROPIC_API_KEY", timeout=timeout
            )
        else:
            adapters[spec] = SimulatedModelAdapter(spec)
    return adapters


def cmd_list(args: argparse.Namespace) -> int:
    from benchmark.loader import load_tasks

    tasks = load_tasks(args.challenges_dir) if args.challenges_dir else load_tasks()
    rows = [
        {
            "task_id": t.task_id,
            "title": t.title,
            "category": t.category,
            "difficulty": t.difficulty,
            "entry_file": t.entry_file,
            "starter_file_count": len(t.starter_files),
            "timeout_sec": t.timeout_sec,
        }
        for t in tasks
    ]
    if args.json:
        print(json.dumps({"total_tasks": len(rows), "tasks": rows}, indent=2))
    else:
        print(f"Loaded {len(rows)} tasks across {len(CATEGORIES)} categories and {len(DIFFICULTIES)} difficulties:")
        for r in rows:
            print(f"  {r['task_id']:<36} [{r['category']:<20} · {r['difficulty']:<6}] {r['title']}")
    return 0


def cmd_audit(args: argparse.Namespace) -> int:
    from benchmark.contamination import audit_task_catalog, write_contamination_audit
    from benchmark.loader import load_tasks

    tasks = load_tasks(args.challenges_dir) if args.challenges_dir else load_tasks()
    if args.out:
        audit = write_contamination_audit(tasks, Path(args.out).expanduser().resolve())
    else:
        audit = audit_task_catalog(tasks)
    summary = {k: v for k, v in audit.items() if k != "task_fingerprints"}
    print(json.dumps(summary, indent=2))
    return 0 if audit["clean"] else 1


def cmd_run(args: argparse.Namespace) -> int:
    from benchmark.cli_adapters import run_parallel_benchmark
    from benchmark.cockpit_v2 import enhance_reports_v2
    from benchmark.contamination import write_contamination_audit
    from benchmark.loader import load_tasks
    from benchmark.post_training import export_post_training_suite
    from benchmark.report import write_reports

    all_tasks = load_tasks(args.challenges_dir) if args.challenges_dir else load_tasks()
    tasks = list(all_tasks)
    if args.task:
        wanted = set(args.task)
        tasks = [t for t in tasks if t.task_id in wanted]
    if args.category:
        tasks = [t for t in tasks if t.category == args.category]
    if args.difficulty:
        tasks = [t for t in tasks if t.difficulty == args.difficulty]
    if args.limit and args.limit > 0:
        tasks = tasks[: args.limit]
    if not tasks:
        print("No tasks matched the selected filters.", file=sys.stderr)
        return 2

    out_dir = Path(args.out).expanduser().resolve()
    out_dir.mkdir(parents=True, exist_ok=True)
    jsonl_path = out_dir / "training_eval_records.jsonl"
    audit_path = out_dir / "contamination_audit.json"
    model_list = [m.strip() for m in args.models.split(",") if m.strip()]
    adapters = build_adapters(model_list, timeout=args.model_timeout)

    summary, results = run_parallel_benchmark(
        tasks,
        adapters,
        samples_per_task=args.samples,
        k=args.k,
        prefer_docker=args.docker or args.require_docker,
        require_docker=args.require_docker,
        max_workers=args.workers,
        out_jsonl=jsonl_path,
    )
    audit = write_contamination_audit(tasks, audit_path)
    pt_manifest = export_post_training_suite(summary, results, tasks, out_dir)
    written = write_reports(summary, results, tasks, out_dir)
    enhanced = enhance_reports_v2(
        out_dir,
        summary,
        results,
        tasks,
        post_training_manifest=pt_manifest,
        contamination_audit=audit,
    )
    payload = {
        "ok": True,
        "run_id": summary.run_id,
        "total_tasks": summary.total_tasks,
        "sandbox_backend": summary.sandbox_backend,
        "contamination_clean": audit["clean"],
        "max_pairwise_ast_jaccard": audit["max_pairwise_ast_jaccard"],
        "post_training": {
            "rlvr_rollout_count": pt_manifest["rlvr_rollout_count"],
            "dpo_pair_count": pt_manifest["dpo_pair_count"],
            "sft_gold_count": pt_manifest["sft_gold_count"],
        },
        "models": [
            {
                "model_id": m.model_id,
                "pass_at_1": round(m.pass_at_1, 4),
                "pass_at_k": round(m.pass_at_k, 4),
                "avg_dense_reward": pt_manifest["per_model"].get(m.model_id, {}).get("avg_dense_reward", 0.0),
                "avg_duration_ms": round(m.avg_duration_ms, 2),
            }
            for m in summary.models
        ],
        "artifacts": {
            "training_jsonl": str(jsonl_path),
            "contamination_audit": str(audit_path),
            **{k: str(v) for k, v in written.items()},
            **{k: str(v) for k, v in enhanced.items()},
            **{k: str(v) for k, v in pt_manifest["paths"].items()},
        },
    }
    print(json.dumps(payload, indent=2))
    return 0


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(
        prog="python3 -m benchmark.cli",
        description="TrueMarch AI Coding & SWE Benchmark Pipeline (50-Task Suite + RLVR/DPO Post-Training Factory)",
    )
    sub = parser.add_subparsers(dest="command", required=True)

    ls_p = sub.add_parser("list", help="List validated coding challenges")
    ls_p.add_argument("--challenges-dir", type=Path, help="Custom challenge directory")
    ls_p.add_argument("--json", action="store_true", help="Emit JSON task inventory")

    au_p = sub.add_parser("audit", help="Run SHA-256 uniqueness, AST clone, and sandbox stdlib contamination audit")
    au_p.add_argument("--challenges-dir", type=Path, help="Custom challenge directory")
    au_p.add_argument("--out", type=Path, help="Optional JSON output path for full contamination audit")

    run_p = sub.add_parser("run", help="Execute benchmark across models, export RLVR/DPO/SFT JSONL, and render reports")
    run_p.add_argument("--challenges-dir", type=Path, help="Custom challenge directory")
    run_p.add_argument(
        "--models",
        default="reference-oracle,frontier-v2-checkpoint,base-sft-v1",
        help="Comma-separated model specs (simulated profiles or codex-cli:<id>, claude-cli:<id>, ollama:<id>, openai:<id>, anthropic:<id>, vllm:<id>)",
    )
    run_p.add_argument("--samples", type=int, default=1, help="Samples per task (n for pass@k)")
    run_p.add_argument("--k", type=int, default=1, help="k for unbiased pass@k")
    run_p.add_argument("--workers", type=int, default=6, help="Concurrent evaluation workers")
    run_p.add_argument("--model-timeout", type=float, default=180.0, help="Per-sample model generation timeout in seconds")
    run_p.add_argument("--task", action="append", help="Filter to specific task_id (repeatable)")
    run_p.add_argument("--limit", type=int, default=0, help="Optional limit on number of tasks after filtering")
    run_p.add_argument("--category", choices=CATEGORIES, help="Filter to a single task category")
    run_p.add_argument("--difficulty", choices=DIFFICULTIES, help="Filter to a single difficulty tier")
    run_p.add_argument("--docker", action="store_true", help="Prefer hardened Docker --network none sandbox")
    run_p.add_argument("--require-docker", action="store_true", help="Require hardened Docker --network none sandbox")
    run_p.add_argument("--out", type=Path, required=True, help="Output directory for JSONL and reports")

    args = parser.parse_args(argv)
    if args.command == "list":
        return cmd_list(args)
    if args.command == "audit":
        return cmd_audit(args)
    return cmd_run(args)


if __name__ == "__main__":
    raise SystemExit(main())
