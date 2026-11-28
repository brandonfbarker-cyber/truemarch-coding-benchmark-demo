"""Unified CLI entrypoint for the TrueMarch AI Coding Benchmark Pipeline."""
from __future__ import annotations

import argparse
import json
import os
from pathlib import Path
import sys

from benchmark.types import CATEGORIES, DIFFICULTIES


def build_adapters(model_names: list[str]):
    from benchmark.runner import (
        AnthropicMessagesAdapter,
        OpenAICompatibleAdapter,
        SimulatedModelAdapter,
    )

    adapters = {}
    for spec in model_names:
        spec = spec.strip()
        if not spec:
            continue
        if spec in ("reference-oracle", "frontier-v2-checkpoint", "base-sft-v1"):
            adapters[spec] = SimulatedModelAdapter(spec)
        elif spec.startswith("openai:"):
            model_id = spec.split(":", 1)[1]
            api_key = os.environ.get("OPENAI_API_KEY", "")
            base_url = os.environ.get("OPENAI_BASE_URL", "https://api.openai.com/v1")
            adapters[spec] = OpenAICompatibleAdapter(model=model_id, api_key=api_key, base_url=base_url)
        elif spec.startswith("vllm:"):
            model_id = spec.split(":", 1)[1]
            api_key = os.environ.get("VLLM_API_KEY", "EMPTY")
            base_url = os.environ.get("VLLM_BASE_URL", "http://127.0.0.1:8000/v1")
            adapters[spec] = OpenAICompatibleAdapter(model=model_id, api_key=api_key, base_url=base_url)
        elif spec.startswith("anthropic:"):
            model_id = spec.split(":", 1)[1]
            api_key = os.environ.get("ANTHROPIC_API_KEY", "")
            adapters[spec] = AnthropicMessagesAdapter(model=model_id, api_key=api_key)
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
            print(f"  {r['task_id']:<32} [{r['category']:<20} · {r['difficulty']:<6}] {r['title']}")
    return 0


def cmd_run(args: argparse.Namespace) -> int:
    from benchmark.loader import load_tasks
    from benchmark.report import write_reports
    from benchmark.runner import run_benchmark

    tasks = load_tasks(args.challenges_dir) if args.challenges_dir else load_tasks()
    if args.category:
        tasks = [t for t in tasks if t.category == args.category]
    if args.difficulty:
        tasks = [t for t in tasks if t.difficulty == args.difficulty]
    if not tasks:
        print("No tasks matched the selected filters.", file=sys.stderr)
        return 2

    out_dir = Path(args.out).expanduser().resolve()
    out_dir.mkdir(parents=True, exist_ok=True)
    jsonl_path = out_dir / "training_eval_records.jsonl"
    model_list = [m.strip() for m in args.models.split(",") if m.strip()]
    adapters = build_adapters(model_list)

    summary, results = run_benchmark(
        tasks,
        adapters,
        samples_per_task=args.samples,
        k=args.k,
        prefer_docker=args.docker,
        out_jsonl=jsonl_path,
    )
    written = write_reports(summary, results, tasks, out_dir)
    payload = {
        "ok": True,
        "run_id": summary.run_id,
        "total_tasks": summary.total_tasks,
        "sandbox_backend": summary.sandbox_backend,
        "models": [
            {
                "model_id": m.model_id,
                "pass_at_1": round(m.pass_at_1, 4),
                "pass_at_k": round(m.pass_at_k, 4),
                "avg_duration_ms": round(m.avg_duration_ms, 2),
            }
            for m in summary.models
        ],
        "artifacts": {
            "training_jsonl": str(jsonl_path),
            **{k: str(v) for k, v in written.items()},
        },
    }
    print(json.dumps(payload, indent=2))
    return 0


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(
        prog="python3 -m benchmark.cli",
        description="TrueMarch AI Coding & SWE Benchmark Pipeline (Milestone 1 Prototype)",
    )
    sub = parser.add_subparsers(dest="command", required=True)

    ls_p = sub.add_parser("list", help="List validated coding challenges")
    ls_p.add_argument("--challenges-dir", type=Path, help="Custom challenge directory")
    ls_p.add_argument("--json", action="store_true", help="Emit JSON task inventory")

    run_p = sub.add_parser("run", help="Execute benchmark across models, export RLVR JSONL, and render reports")
    run_p.add_argument("--challenges-dir", type=Path, help="Custom challenge directory")
    run_p.add_argument(
        "--models",
        default="reference-oracle,frontier-v2-checkpoint,base-sft-v1",
        help="Comma-separated model specs (simulated profiles or openai:<id>, anthropic:<id>, vllm:<id>)",
    )
    run_p.add_argument("--samples", type=int, default=1, help="Samples per task (n for pass@k)")
    run_p.add_argument("--k", type=int, default=1, help="k for unbiased pass@k")
    run_p.add_argument("--category", choices=CATEGORIES, help="Filter to a single task category")
    run_p.add_argument("--difficulty", choices=DIFFICULTIES, help="Filter to a single difficulty tier")
    run_p.add_argument("--docker", action="store_true", help="Prefer hardened Docker --network none sandbox")
    run_p.add_argument("--out", type=Path, required=True, help="Output directory for JSONL and reports")

    args = parser.parse_args(argv)
    return cmd_list(args) if args.command == "list" else cmd_run(args)


if __name__ == "__main__":
    raise SystemExit(main())
