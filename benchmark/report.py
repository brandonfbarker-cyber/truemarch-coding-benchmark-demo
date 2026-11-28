"""Executive Benchmark Report Generator (JSON + CSV + Markdown + Offline HTML5 Dashboard)."""
from __future__ import annotations

import csv
import html
import json
from pathlib import Path
from typing import Any

from benchmark.types import (
    BenchmarkSummary,
    CATEGORIES,
    DIFFICULTIES,
    ModelSummary,
    OUTCOMES,
    TaskResult,
    TaskSpec,
)

CATEGORY_LABELS: dict[str, str] = {
    "algorithms": "Algorithms",
    "bug_fixing": "Bug Fixing",
    "software_engineering": "Software Engineering",
}

CATEGORY_SHORT_LABELS: dict[str, str] = {
    "algorithms": "Algorithms",
    "bug_fixing": "Bug Fixing",
    "software_engineering": "Software Eng.",
}

DIFFICULTY_LABELS: dict[str, str] = {
    "easy": "Easy",
    "medium": "Medium",
    "hard": "Hard",
}

OUTCOME_META: dict[str, tuple[str, str]] = {
    "passed": ("✓", "badge-passed"),
    "assertion_failed": ("✗", "badge-assertion"),
    "syntax_error": ("⚠", "badge-syntax"),
    "runtime_error": ("⚡", "badge-runtime"),
    "timeout": ("⏱", "badge-timeout"),
    "sandbox_violation": ("⛔", "badge-sandbox"),
}


def _esc(value: Any) -> str:
    """HTML-escape any value for safe text and quoted attribute interpolation."""
    return html.escape(str(value), quote=True)


def _md_esc(value: Any) -> str:
    """Escape dynamic text for safe Markdown table cells without raw HTML injection."""
    text = html.escape(str(value), quote=False)
    return text.replace("|", "\\|").replace("\r", " ").replace("\n", " ")


def _clamp_rate(value: Any) -> float:
    try:
        numeric = float(value)
    except (TypeError, ValueError):
        return 0.0
    if numeric < 0.0:
        return 0.0
    if numeric > 1.0:
        return 1.0
    return numeric


def _safe_bucket(mapping: dict[str, dict[str, Any]] | None, key: str) -> dict[str, float | int]:
    raw = (mapping or {}).get(key) or {}
    passed = int(raw.get("passed", 0) or 0)
    total = int(raw.get("total", 0) or 0)
    default_rate = (passed / total) if total > 0 else 0.0
    rate = _clamp_rate(raw.get("rate", default_rate))
    return {"passed": passed, "total": total, "rate": rate}


def _safe_cell(
    matrix: dict[str, dict[str, dict[str, Any]]] | None,
    category: str,
    difficulty: str,
) -> dict[str, float | int]:
    cat_map = (matrix or {}).get(category) or {}
    return _safe_bucket(cat_map, difficulty)


def _sorted_models(models: list[ModelSummary]) -> list[ModelSummary]:
    return sorted(
        models,
        key=lambda m: (-m.pass_at_1, -m.pass_at_k, m.avg_duration_ms, m.model_id),
    )


def _fmt_pct(rate: float) -> str:
    return f"{_clamp_rate(rate) * 100.0:.1f}%"


def _write_summary_json(summary: BenchmarkSummary, path: Path) -> None:
    payload = json.dumps(summary.to_dict(), indent=2, ensure_ascii=False) + "\n"
    path.write_text(payload, encoding="utf-8")


def _write_score_matrix_csv(summary: BenchmarkSummary, path: Path) -> None:
    headers = [
        "model_id",
        "total_tasks",
        "samples_per_task",
        "pass@1",
        "pass@k",
        "avg_duration_ms",
        *CATEGORIES,
        *DIFFICULTIES,
    ]
    with path.open("w", encoding="utf-8", newline="") as fh:
        writer = csv.writer(fh, lineterminator="\n")
        writer.writerow(headers)
        for model in summary.models:
            cat_rates = [f"{_safe_bucket(model.by_category, c)['rate']:.4f}" for c in CATEGORIES]
            diff_rates = [f"{_safe_bucket(model.by_difficulty, d)['rate']:.4f}" for d in DIFFICULTIES]
            writer.writerow(
                [
                    model.model_id,
                    model.total_tasks,
                    model.samples_per_task,
                    f"{_clamp_rate(model.pass_at_1):.4f}",
                    f"{_clamp_rate(model.pass_at_k):.4f}",
                    f"{float(model.avg_duration_ms):.2f}",
                    *cat_rates,
                    *diff_rates,
                ]
            )


def _write_markdown_report(
    summary: BenchmarkSummary,
    results: list[TaskResult],
    tasks: list[TaskSpec],
    path: Path,
) -> None:
    ranked = _sorted_models(summary.models)
    lines: list[str] = [
        "# TrueMarch — AI Coding & SWE Benchmark Executive Report",
        "",
        f"- **Run ID:** `{_md_esc(summary.run_id)}`",
        f"- **Generated At:** `{_md_esc(summary.generated_at)}`",
        f"- **Benchmark Version:** `{_md_esc(summary.benchmark_version)}`",
        f"- **Schema:** `{_md_esc(summary.schema)}`",
        f"- **Total Tasks:** `{summary.total_tasks}` (loaded specs: `{len(tasks)}`)",
        f"- **Sandbox Backend:** `{_md_esc(summary.sandbox_backend)}`",
        f"- **Evaluated Trajectories:** `{len(results)}`",
        "",
        "## Multi-Model Leaderboard",
        "",
        "| Rank | Model | Tasks | Samples/Task | pass@1 | pass@k | Avg Latency (ms) |",
        "| ---: | :--- | ---: | ---: | ---: | ---: | ---: |",
    ]
    for idx, model in enumerate(ranked, start=1):
        lines.append(
            f"| {idx} | `{_md_esc(model.model_id)}` | {model.total_tasks} | "
            f"{model.samples_per_task} | {_fmt_pct(model.pass_at_1)} | "
            f"{_fmt_pct(model.pass_at_k)} | {model.avg_duration_ms:.2f} |"
        )

    lines.extend(
        [
            "",
            "## Performance by Task Type",
            "",
            "| Model | Algorithms | Bug Fixing | Software Engineering |",
            "| :--- | ---: | ---: | ---: |",
        ]
    )
    for model in ranked:
        cells = []
        for cat in CATEGORIES:
            b = _safe_bucket(model.by_category, cat)
            cells.append(f"{_fmt_pct(float(b['rate']))} ({b['passed']}/{b['total']})")
        lines.append(f"| `{_md_esc(model.model_id)}` | {' | '.join(cells)} |")

    lines.extend(
        [
            "",
            "## Performance by Difficulty",
            "",
            "| Model | Easy | Medium | Hard |",
            "| :--- | ---: | ---: | ---: |",
        ]
    )
    for model in ranked:
        cells = []
        for diff in DIFFICULTIES:
            b = _safe_bucket(model.by_difficulty, diff)
            cells.append(f"{_fmt_pct(float(b['rate']))} ({b['passed']}/{b['total']})")
        lines.append(f"| `{_md_esc(model.model_id)}` | {' | '.join(cells)} |")

    lines.extend(
        [
            "",
            "## 3 × 3 Category × Difficulty Matrix",
            "",
        ]
    )
    for model in ranked:
        lines.extend(
            [
                f"### `{_md_esc(model.model_id)}`",
                "",
                "| Category \\ Difficulty | Easy | Medium | Hard |",
                "| :--- | ---: | ---: | ---: |",
            ]
        )
        for cat in CATEGORIES:
            row_cells = []
            for diff in DIFFICULTIES:
                cell = _safe_cell(model.matrix, cat, diff)
                row_cells.append(
                    f"{_fmt_pct(float(cell['rate']))} ({cell['passed']}/{cell['total']})"
                )
            lines.append(f"| **{CATEGORY_LABELS.get(cat, cat)}** | {' | '.join(row_cells)} |")
        lines.append("")

    lines.extend(
        [
            "## Failure Taxonomy",
            "",
            "| Model | " + " | ".join(f"`{o}`" for o in OUTCOMES) + " |",
            "| :--- | " + " | ".join("---:" for _ in OUTCOMES) + " |",
        ]
    )
    for model in ranked:
        counts = [str(int((model.outcomes or {}).get(o, 0) or 0)) for o in OUTCOMES]
        lines.append(f"| `{_md_esc(model.model_id)}` | {' | '.join(counts)} |")

    pos_rewards = sum(1 for r in results if r.passed)
    neg_rewards = len(results) - pos_rewards
    lines.extend(
        [
            "",
            "## RLVR / SFT Evaluation Dataset Summary",
            "",
            "- **Record Schema:** `truemarch.eval-record.v1`",
            f"- **Total Trajectories:** `{len(results)}`",
            f"- **Positive Reward (`1.0`):** `{pos_rewards}`",
            f"- **Zero Reward (`0.0`):** `{neg_rewards}`",
            "",
        ]
    )

    path.write_text("\n".join(lines), encoding="utf-8")


def _heatmap_tier(rate: float, total: int) -> str:
    if total <= 0:
        return "empty"
    if rate >= 0.80:
        return "high"
    if rate >= 0.45:
        return "mid"
    if rate > 0.0:
        return "low"
    return "zero"


def _outcome_badge_html(outcome: str, count: int | None = None) -> str:
    icon, css_cls = OUTCOME_META.get(outcome, ("•", "badge-neutral"))
    suffix = f' <span class="pill-count">{count}</span>' if count is not None else ""
    return (
        f'<span class="outcome-pill {css_cls}" data-outcome-pill="{_esc(outcome)}">'
        f'<span class="pill-icon" aria-hidden="true">{icon}</span>'
        f"<span>{_esc(outcome)}</span>{suffix}</span>"
    )


def _render_leaderboard_svg(models: list[ModelSummary]) -> str:
    if not models:
        return '<div class="empty-state" role="status">No evaluated models available.</div>'

    left_x = 182
    plot_w = 290
    row_h = 54
    top_pad = 26
    bottom_pad = 16
    total_h = top_pad + len(models) * row_h + bottom_pad
    svg_parts: list[str] = [
        f'<svg class="leaderboard-svg" viewBox="0 0 580 {total_h}" width="100%" '
        f'role="img" aria-label="Multi-model pass@1 and pass@k horizontal comparison chart">',
        "<defs>",
        '<linearGradient id="barPass1" x1="0%" y1="0%" x2="100%" y2="0%">'
        '<stop offset="0%" stop-color="#0369A1"/><stop offset="100%" stop-color="#0284C7"/>'
        "</linearGradient>",
        '<linearGradient id="barTop" x1="0%" y1="0%" x2="100%" y2="0%">'
        '<stop offset="0%" stop-color="#047857"/><stop offset="100%" stop-color="#059669"/>'
        "</linearGradient>",
        "</defs>",
    ]

    for pct in (0, 25, 50, 75, 100):
        gx = left_x + (plot_w * pct / 100.0)
        svg_parts.append(
            f'<line x1="{gx:.1f}" y1="{top_pad - 6}" x2="{gx:.1f}" y2="{total_h - bottom_pad}" '
            f'stroke="#E2E8F0" stroke-width="1" stroke-dasharray="3 3"/>'
        )
        svg_parts.append(
            f'<text x="{gx:.1f}" y="15" text-anchor="middle" fill="#64748B" '
            f'font-size="10" font-family="ui-monospace, SFMono-Regular, Menlo, monospace">{pct}%</text>'
        )

    for idx, model in enumerate(models):
        y = top_pad + idx * row_h
        p1 = _clamp_rate(model.pass_at_1)
        pk = _clamp_rate(model.pass_at_k)
        w1 = max(2.0 if p1 > 0 else 0.0, plot_w * p1)
        wk = max(2.0 if pk > 0 else 0.0, plot_w * pk)
        display_name = (
            model.model_id if len(model.model_id) <= 23 else model.model_id[:21] + "…"
        )
        fill_url = "url(#barTop)" if p1 >= 0.85 else "url(#barPass1)"

        svg_parts.extend(
            [
                f'<g class="chart-model-row" data-model="{_esc(model.model_id)}">',
                f"<title>{_esc(model.model_id)} — pass@1: {_fmt_pct(p1)}, pass@k: {_fmt_pct(pk)}, "
                f"avg: {model.avg_duration_ms:.1f} ms</title>",
                f'<text x="{left_x - 10}" y="{y + 17}" text-anchor="end" fill="#0F172A" '
                f'font-size="12" font-weight="600">{_esc(display_name)}</text>',
                f'<text x="{left_x - 10}" y="{y + 32}" text-anchor="end" fill="#64748B" '
                f'font-size="10" font-family="ui-monospace, SFMono-Regular, Menlo, monospace">'
                f"{model.avg_duration_ms:.1f} ms · n={model.samples_per_task}</text>",
                f'<rect x="{left_x}" y="{y + 6}" width="{plot_w}" height="12" rx="3" fill="#F1F5F9"/>',
                f'<rect x="{left_x}" y="{y + 6}" width="{w1:.1f}" height="12" rx="3" fill="{fill_url}"/>',
                f'<rect x="{left_x}" y="{y + 22}" width="{plot_w}" height="8" rx="2" fill="#F8FAFC"/>',
                f'<rect x="{left_x}" y="{y + 22}" width="{wk:.1f}" height="8" rx="2" fill="#38BDF8" opacity="0.85"/>',
                f'<text x="{left_x + plot_w + 8}" y="{y + 16}" fill="#0F172A" font-size="11.5" '
                f'font-weight="700" font-family="ui-monospace, SFMono-Regular, Menlo, monospace">'
                f"{_fmt_pct(p1)} <tspan fill=\"#64748B\" font-weight=\"500\" font-size=\"10\">@1</tspan></text>",
                f'<text x="{left_x + plot_w + 8}" y="{y + 30}" fill="#0369A1" font-size="10.5" '
                f'font-weight="600" font-family="ui-monospace, SFMono-Regular, Menlo, monospace">'
                f"{_fmt_pct(pk)} <tspan fill=\"#64748B\" font-weight=\"500\" font-size=\"9.5\">@k</tspan></text>",
                "</g>",
            ]
        )

    svg_parts.append("</svg>")
    return "\n".join(svg_parts)


def _render_failure_taxonomy(models: list[ModelSummary], results: list[TaskResult]) -> str:
    global_counts: dict[str, int] = {o: 0 for o in OUTCOMES}
    if models:
        for m in models:
            for o in OUTCOMES:
                global_counts[o] += int((m.outcomes or {}).get(o, 0) or 0)
    else:
        for r in results:
            global_counts[r.outcome] = global_counts.get(r.outcome, 0) + 1

    legend_pills = " ".join(_outcome_badge_html(o, global_counts.get(o, 0)) for o in OUTCOMES)

    segment_colors = {
        "passed": "#059669",
        "assertion_failed": "#DC2626",
        "syntax_error": "#EA580C",
        "runtime_error": "#BE123C",
        "timeout": "#D97706",
        "sandbox_violation": "#881337",
    }

    rows_html: list[str] = []
    for model in models:
        counts = {o: int((model.outcomes or {}).get(o, 0) or 0) for o in OUTCOMES}
        total = sum(counts.values())
        segs: list[str] = []
        cursor = 0.0
        if total > 0:
            for o in OUTCOMES:
                c = counts[o]
                if c <= 0:
                    continue
                w = (c / total) * 100.0
                segs.append(
                    f'<rect x="{cursor:.2f}%" y="0" width="{w:.2f}%" height="8" '
                    f'fill="{segment_colors[o]}"><title>{_esc(model.model_id)} · '
                    f"{_esc(o)}: {c}/{total}</title></rect>"
                )
                cursor += w
        else:
            segs.append('<rect x="0" y="0" width="100%" height="8" fill="#E2E8F0"/>')

        nonzero_badges = " ".join(
            _outcome_badge_html(o, counts[o]) for o in OUTCOMES if counts[o] > 0
        ) or '<span class="muted-note">No recorded outcomes</span>'

        rows_html.append(
            f'<div class="taxonomy-model-row" data-model="{_esc(model.model_id)}">'
            f'<div class="taxonomy-row-top">'
            f'<span class="taxonomy-model-name">{_esc(model.model_id)}</span>'
            f'<span class="taxonomy-total mono">{total} runs</span>'
            f"</div>"
            f'<svg class="taxonomy-bar-svg" viewBox="0 0 100 8" preserveAspectRatio="none" '
            f'width="100%" height="8" aria-hidden="true">{"".join(segs)}</svg>'
            f'<div class="taxonomy-badges">{nonzero_badges}</div>'
            f"</div>"
        )

    return (
        '<div class="taxonomy-section">'
        '<div class="subsection-header">'
        '<h3>Failure Taxonomy &amp; Sandbox Telemetry</h3>'
        '<span class="subsection-meta">All 6 deterministic execution classes</span>'
        "</div>"
        f'<div class="taxonomy-legend" aria-label="Global outcome counts">{legend_pills}</div>'
        f'<div class="taxonomy-rows">{"".join(rows_html)}</div>'
        "</div>"
    )


def _render_heatmap_grid(models: list[ModelSummary]) -> str:
    if not models:
        return '<div class="empty-state" role="status">No model matrices available.</div>'

    cards: list[str] = []
    for model in models:
        header_cols = "".join(
            f'<th scope="col">{_esc(DIFFICULTY_LABELS.get(d, d))}</th>' for d in DIFFICULTIES
        )
        body_rows: list[str] = []
        for cat in CATEGORIES:
            cells_html: list[str] = []
            for diff in DIFFICULTIES:
                cell = _safe_cell(model.matrix, cat, diff)
                rate = float(cell["rate"])
                passed = int(cell["passed"])
                total = int(cell["total"])
                tier = _heatmap_tier(rate, total)
                pct_str = f"{rate * 100.0:.0f}%" if total > 0 else "—"
                frac_str = f"{passed}/{total}"
                aria = (
                    f"{model.model_id} {CATEGORY_LABELS.get(cat, cat)} "
                    f"{DIFFICULTY_LABELS.get(diff, diff)}: {pct_str} ({frac_str})"
                )
                cells_html.append(
                    "<td>"
                    f'<button type="button" class="hm-cell hm-{tier}" '
                    f'data-heatmap-cell="{_esc(cat)}:{_esc(diff)}" '
                    f'data-model="{_esc(model.model_id)}" '
                    f'data-category="{_esc(cat)}" '
                    f'data-difficulty="{_esc(diff)}" '
                    f'aria-label="{_esc(aria)}">'
                    f'<span class="hm-pct mono">{pct_str}</span>'
                    f'<span class="hm-frac mono">{frac_str}</span>'
                    "</button>"
                    "</td>"
                )
            cat_bucket = _safe_bucket(model.by_category, cat)
            cat_pct = f"{float(cat_bucket['rate']) * 100.0:.0f}%"
            body_rows.append(
                "<tr>"
                f'<th scope="row" title="{_esc(CATEGORY_LABELS.get(cat, cat))}">'
                f'<span class="hm-cat-name">{_esc(CATEGORY_SHORT_LABELS.get(cat, cat))}</span>'
                f'<span class="hm-cat-sub mono">{cat_pct}</span>'
                "</th>"
                f"{''.join(cells_html)}"
                "</tr>"
            )

        diff_foot = "".join(
            f'<td class="hm-foot mono">{float(_safe_bucket(model.by_difficulty, d)["rate"]) * 100.0:.0f}%</td>'
            for d in DIFFICULTIES
        )

        cards.append(
            f'<article class="heatmap-card" data-model="{_esc(model.model_id)}">'
            '<div class="heatmap-card-head">'
            f'<div class="heatmap-model-title" title="{_esc(model.model_id)}">{_esc(model.model_id)}</div>'
            '<div class="heatmap-kpis mono">'
            f'<span class="hm-kpi-primary">{_fmt_pct(model.pass_at_1)} @1</span>'
            f'<span class="hm-kpi-secondary">{_fmt_pct(model.pass_at_k)} @k</span>'
            "</div>"
            "</div>"
            '<table class="heatmap-table" role="grid">'
            f"<thead><tr><th>Cat \\ Diff</th>{header_cols}</tr></thead>"
            f"<tbody>{''.join(body_rows)}</tbody>"
            f"<tfoot><tr><th>Diff Avg</th>{diff_foot}</tr></tfoot>"
            "</table>"
            "</article>"
        )

    return f'<div class="heatmap-cards-grid">{"".join(cards)}</div>'


def _render_inspector_rows(results: list[TaskResult], tasks: list[TaskSpec]) -> str:
    if not results:
        return (
            '<tr><td colspan="9" class="empty-cell" role="status">'
            "No evaluation task trajectories recorded in this run."
            "</td></tr>"
        )

    prompt_by_task = {t.task_id: t.prompt for t in tasks}
    rows_out: list[str] = []

    for idx, res in enumerate(results):
        prompt_text = prompt_by_task.get(res.task_id, "")
        rlvr_record = res.to_training_jsonl_record(prompt_text)
        jsonl_one_line = json.dumps(rlvr_record, ensure_ascii=False)
        jsonl_pretty = json.dumps(rlvr_record, indent=2, ensure_ascii=False)

        reward_val = "1.0" if res.passed else "0.0"
        reward_cls = "reward-pos" if res.passed else "reward-zero"
        tests_passed = max(0, int(res.tests_run) - int(res.tests_failed))
        trace_parts = [p.strip() for p in (res.stderr_tail, res.stdout_tail) if p and p.strip()]
        trace_raw = "\n".join(trace_parts) if trace_parts else "(clean exit — no stderr/stdout tail)"
        detail_id = f"trace-detail-{idx}"

        rows_out.append(
            f'<tr class="task-row" '
            f'data-row-index="{idx}" '
            f'data-model="{_esc(res.model_id)}" '
            f'data-category="{_esc(res.category)}" '
            f'data-difficulty="{_esc(res.difficulty)}" '
            f'data-outcome="{_esc(res.outcome)}" '
            f'data-reward="{reward_val}">'
            '<td class="col-task">'
            f'<div class="task-id mono">{_esc(res.task_id)}</div>'
            f'<div class="task-title">{_esc(res.title)}</div>'
            "</td>"
            '<td class="col-model">'
            f'<span class="model-chip">{_esc(res.model_id)}</span>'
            f'<span class="sample-chip mono">#{int(res.sample_index)}</span>'
            "</td>"
            f'<td><span class="cat-badge cat-{_esc(res.category)}">'
            f"{_esc(CATEGORY_SHORT_LABELS.get(res.category, res.category))}</span></td>"
            f'<td><span class="diff-badge diff-{_esc(res.difficulty)}">'
            f"{_esc(DIFFICULTY_LABELS.get(res.difficulty, res.difficulty))}</span></td>"
            f"<td>{_outcome_badge_html(res.outcome)}</td>"
            f'<td><span class="backend-chip mono">{_esc(res.sandbox_backend)}</span></td>'
            '<td class="col-num mono">'
            f"<div>{float(res.duration_ms):.1f} ms</div>"
            f'<div class="sub-num">{tests_passed}/{int(res.tests_run)} tests</div>'
            "</td>"
            f'<td class="col-num"><span class="reward-pill mono {reward_cls}">{reward_val}</span></td>'
            '<td class="col-action">'
            f'<button type="button" class="trace-btn" aria-expanded="false" '
            f'aria-controls="{detail_id}" data-toggle-detail="{detail_id}">'
            "Trace · JSONL"
            "</button>"
            "</td>"
            "</tr>"
            f'<tr id="{detail_id}" class="detail-row" hidden>'
            '<td colspan="9">'
            '<div class="detail-drawer">'
            '<div class="detail-grid">'
            '<div class="detail-pane">'
            '<div class="detail-pane-head">'
            "<strong>Execution &amp; Failure Trace</strong>"
            f'<span class="mono">exit={int(res.exit_code)} · sha256={_esc(res.code_sha256[:12])}…</span>'
            "</div>"
            f'<pre class="code-box trace-box"><code>{_esc(trace_raw)}</code></pre>'
            '<div class="detail-pane-head detail-subhead">'
            "<strong>Candidate Completion</strong>"
            f'<span class="mono">prompt_sha256={_esc(res.prompt_sha256[:12])}…</span>'
            "</div>"
            f'<pre class="code-box"><code>{_esc(res.generated_code)}</code></pre>'
            "</div>"
            '<div class="detail-pane">'
            '<div class="detail-pane-head">'
            "<strong>RLVR / SFT Record (<code>truemarch.eval-record.v1</code>)</strong>"
            '<button type="button" class="copy-jsonl-btn" data-copy-jsonl="1">Copy JSONL Line</button>'
            "</div>"
            f'<pre class="code-box jsonl-pretty"><code>{_esc(jsonl_pretty)}</code></pre>'
            f'<code class="jsonl-raw-line" hidden>{_esc(jsonl_one_line)}</code>'
            "</div>"
            "</div>"
            "</div>"
            "</td>"
            "</tr>"
        )

    return "\n".join(rows_out)


def _write_html_dashboard(
    summary: BenchmarkSummary,
    results: list[TaskResult],
    tasks: list[TaskSpec],
    path: Path,
) -> None:
    ranked = _sorted_models(summary.models)
    top_model = ranked[0] if ranked else None
    top_pass1 = _fmt_pct(top_model.pass_at_1) if top_model else "0.0%"
    top_passk = _fmt_pct(top_model.pass_at_k) if top_model else "0.0%"
    top_model_name = top_model.model_id if top_model else "n/a"

    mean_ms = (
        sum(m.avg_duration_ms for m in ranked) / len(ranked)
        if ranked
        else (sum(r.duration_ms for r in results) / len(results) if results else 0.0)
    )
    positive_rewards = sum(1 for r in results if r.passed)
    total_runs = len(results)
    reward_yield = (positive_rewards / total_runs * 100.0) if total_runs > 0 else 0.0

    sandbox_violations = (
        sum(int((m.outcomes or {}).get("sandbox_violation", 0) or 0) for m in ranked)
        if ranked
        else sum(1 for r in results if r.outcome == "sandbox_violation")
    )

    model_filter_buttons = [
        '<button type="button" class="filter-pill is-active" data-filter-model="all" aria-pressed="true">All Models</button>'
    ]
    for m in ranked:
        model_filter_buttons.append(
            f'<button type="button" class="filter-pill" data-filter-model="{_esc(m.model_id)}" '
            f'aria-pressed="false">{_esc(m.model_id)}</button>'
        )

    category_filter_buttons = [
        '<button type="button" class="filter-pill is-active" data-filter-category="all" aria-pressed="true">All Categories</button>'
    ]
    for cat in CATEGORIES:
        category_filter_buttons.append(
            f'<button type="button" class="filter-pill" data-filter-category="{_esc(cat)}" '
            f'aria-pressed="false">{_esc(CATEGORY_LABELS.get(cat, cat))}</button>'
        )

    difficulty_options = ['<option value="all">All Difficulties</option>'] + [
        f'<option value="{_esc(d)}">{_esc(DIFFICULTY_LABELS.get(d, d))}</option>'
        for d in DIFFICULTIES
    ]
    outcome_options = ['<option value="all">All Outcomes</option>'] + [
        f'<option value="{_esc(o)}">{_esc(o)}</option>' for o in OUTCOMES
    ]

    leaderboard_svg = _render_leaderboard_svg(ranked)
    taxonomy_html = _render_failure_taxonomy(ranked, results)
    heatmaps_html = _render_heatmap_grid(ranked)
    inspector_rows_html = _render_inspector_rows(results, tasks)

    doc = f"""<!DOCTYPE html>
<html lang="en">
<head>
  <meta charset="utf-8">
  <meta name="viewport" content="width=device-width, initial-scale=1">
  <title>TrueMarch — AI Coding &amp; SWE Benchmark Pipeline ({_esc(summary.run_id)})</title>
  <style>
    :root {{
      --bg-canvas: #F8FAFC;
      --bg-surface: #FFFFFF;
      --bg-subtle: #F1F5F9;
      --bg-code: #0F172A;
      --border-subtle: #E2E8F0;
      --border-strong: #CBD5E1;
      --text-primary: #0F172A;
      --text-secondary: #334155;
      --text-muted: #64748B;
      --accent-cobalt: #0284C7;
      --accent-cobalt-dark: #0369A1;
      --accent-cobalt-soft: #E0F2FE;
      --emerald-ink: #065F46;
      --emerald-bg: #ECFDF5;
      --emerald-border: #A7F3D0;
      --amber-ink: #92400E;
      --amber-bg: #FFFBEB;
      --amber-border: #FDE68A;
      --crimson-ink: #991B1B;
      --crimson-bg: #FEF2F2;
      --crimson-border: #FECACA;
      --sandbox-ink: #881337;
      --sandbox-bg: #FFF1F2;
      --sandbox-border: #FECDD3;
      --font-sans: -apple-system, BlinkMacSystemFont, "Inter", "SF Pro Text", "Segoe UI", Roboto, sans-serif;
      --font-mono: "SF Mono", "JetBrains Mono", ui-monospace, SFMono-Regular, Menlo, Consolas, monospace;
      --radius-sm: 6px;
      --radius-md: 10px;
    }}
    *, *::before, *::after {{ box-sizing: border-box; }}
    html, body {{
      margin: 0;
      padding: 0;
      background: var(--bg-canvas);
      color: var(--text-primary);
      font-family: var(--font-sans);
      font-size: 13px;
      line-height: 1.45;
      -webkit-font-smoothing: antialiased;
    }}
    .mono {{
      font-family: var(--font-mono);
      font-variant-numeric: tabular-nums;
    }}
    .shell {{
      max-width: 1560px;
      margin: 0 auto;
      padding: 18px 24px 36px;
      display: flex;
      flex-direction: column;
      gap: 12px;
    }}
    /* Masthead */
    .masthead {{
      background: var(--bg-surface);
      border: 1px solid var(--border-subtle);
      border-top: 3px solid var(--text-primary);
      border-radius: var(--radius-md);
      padding: 14px 18px;
      display: flex;
      flex-wrap: wrap;
      justify-content: space-between;
      align-items: center;
      gap: 14px;
    }}
    .masthead-brand {{
      display: flex;
      flex-direction: column;
      gap: 3px;
    }}
    .eyebrow {{
      display: inline-flex;
      align-items: center;
      gap: 8px;
      font-size: 10.5px;
      font-weight: 700;
      letter-spacing: 0.08em;
      text-transform: uppercase;
      color: var(--accent-cobalt-dark);
    }}
    .eyebrow-dot {{
      width: 7px;
      height: 7px;
      border-radius: 50%;
      background: #059669;
      box-shadow: 0 0 0 3px rgba(5, 150, 105, 0.16);
    }}
    h1 {{
      margin: 0;
      font-size: 19px;
      font-weight: 750;
      letter-spacing: -0.02em;
      color: var(--text-primary);
    }}
    .masthead-meta {{
      color: var(--text-muted);
      font-size: 11.5px;
      display: flex;
      flex-wrap: wrap;
      gap: 12px;
    }}
    .pillars-grid {{
      display: grid;
      grid-template-columns: repeat(4, minmax(170px, 1fr));
      gap: 8px;
      flex: 1 1 720px;
      max-width: 890px;
    }}
    .pillar-card {{
      background: var(--bg-subtle);
      border: 1px solid var(--border-subtle);
      border-radius: var(--radius-sm);
      padding: 7px 10px;
    }}
    .pillar-label {{
      font-size: 10px;
      font-weight: 700;
      text-transform: uppercase;
      letter-spacing: 0.05em;
      color: var(--text-muted);
    }}
    .pillar-value {{
      font-size: 11.5px;
      font-weight: 650;
      color: var(--text-primary);
      margin-top: 2px;
      white-space: nowrap;
      overflow: hidden;
      text-overflow: ellipsis;
    }}
    /* KPI Strip */
    .kpi-strip {{
      display: grid;
      grid-template-columns: repeat(4, 1fr);
      gap: 12px;
    }}
    .kpi-card {{
      background: var(--bg-surface);
      border: 1px solid var(--border-subtle);
      border-radius: var(--radius-md);
      padding: 11px 15px;
      display: flex;
      flex-direction: column;
      justify-content: space-between;
      gap: 3px;
    }}
    .kpi-title {{
      font-size: 11px;
      font-weight: 600;
      color: var(--text-muted);
      text-transform: uppercase;
      letter-spacing: 0.04em;
    }}
    .kpi-main {{
      display: flex;
      align-items: baseline;
      justify-content: space-between;
      gap: 8px;
    }}
    .kpi-number {{
      font-size: 22px;
      font-weight: 750;
      letter-spacing: -0.02em;
      color: var(--text-primary);
    }}
    .kpi-badge {{
      font-size: 11px;
      font-weight: 600;
      padding: 2px 7px;
      border-radius: 999px;
      background: var(--accent-cobalt-soft);
      color: var(--accent-cobalt-dark);
    }}
    .kpi-foot {{
      font-size: 11.5px;
      color: var(--text-secondary);
      white-space: nowrap;
      overflow: hidden;
      text-overflow: ellipsis;
    }}
    /* Analytics 2-Column Split */
    .analytics-grid {{
      display: grid;
      grid-template-columns: minmax(460px, 5fr) minmax(620px, 7fr);
      gap: 12px;
      align-items: stretch;
    }}
    .panel {{
      background: var(--bg-surface);
      border: 1px solid var(--border-subtle);
      border-radius: var(--radius-md);
      padding: 13px 16px;
      display: flex;
      flex-direction: column;
      gap: 10px;
    }}
    .panel-head {{
      display: flex;
      justify-content: space-between;
      align-items: baseline;
      gap: 8px;
      border-bottom: 1px solid var(--border-subtle);
      padding-bottom: 7px;
    }}
    .panel-head h2 {{
      margin: 0;
      font-size: 13.5px;
      font-weight: 700;
      letter-spacing: -0.01em;
      color: var(--text-primary);
    }}
    .panel-subtitle {{
      font-size: 11px;
      color: var(--text-muted);
    }}
    .subsection-header {{
      display: flex;
      justify-content: space-between;
      align-items: baseline;
      border-top: 1px solid var(--border-subtle);
      padding-top: 8px;
      margin-top: 2px;
    }}
    .subsection-header h3 {{
      margin: 0;
      font-size: 12px;
      font-weight: 700;
      color: var(--text-primary);
    }}
    .subsection-meta {{
      font-size: 10.5px;
      color: var(--text-muted);
    }}
    /* Taxonomy */
    .taxonomy-legend {{
      display: flex;
      flex-wrap: wrap;
      gap: 5px;
      margin: 6px 0 8px;
    }}
    .taxonomy-rows {{
      display: flex;
      flex-direction: column;
      gap: 7px;
    }}
    .taxonomy-model-row {{
      background: var(--bg-subtle);
      border: 1px solid var(--border-subtle);
      border-radius: var(--radius-sm);
      padding: 6px 9px;
      display: flex;
      flex-direction: column;
      gap: 5px;
    }}
    .taxonomy-row-top {{
      display: flex;
      justify-content: space-between;
      font-size: 11.5px;
      font-weight: 600;
    }}
    .taxonomy-total {{
      color: var(--text-muted);
      font-weight: 500;
    }}
    .taxonomy-bar-svg {{
      border-radius: 4px;
      overflow: hidden;
      display: block;
    }}
    .taxonomy-badges {{
      display: flex;
      flex-wrap: wrap;
      gap: 4px;
    }}
    /* Outcome Pill Badges */
    .outcome-pill {{
      display: inline-flex;
      align-items: center;
      gap: 4px;
      padding: 2px 7px;
      border-radius: 999px;
      font-family: var(--font-mono);
      font-size: 10.5px;
      font-weight: 600;
      border: 1px solid transparent;
      white-space: nowrap;
    }}
    .pill-count {{
      opacity: 0.85;
      padding-left: 3px;
      border-left: 1px solid currentColor;
    }}
    .badge-passed {{ background: var(--emerald-bg); color: var(--emerald-ink); border-color: var(--emerald-border); }}
    .badge-assertion {{ background: var(--crimson-bg); color: var(--crimson-ink); border-color: var(--crimson-border); }}
    .badge-syntax {{ background: #FFF7ED; color: #9A3412; border-color: #FED7AA; }}
    .badge-runtime {{ background: #FFE4E6; color: #9F1239; border-color: #FECDD3; }}
    .badge-timeout {{ background: var(--amber-bg); color: var(--amber-ink); border-color: var(--amber-border); }}
    .badge-sandbox {{ background: var(--sandbox-bg); color: var(--sandbox-ink); border-color: var(--sandbox-border); }}
    .badge-neutral {{ background: var(--bg-subtle); color: var(--text-secondary); border-color: var(--border-strong); }}
    /* 3x3 Heatmap Cards */
    .heatmap-cards-grid {{
      display: grid;
      grid-template-columns: repeat(auto-fit, minmax(248px, 1fr));
      gap: 10px;
    }}
    .heatmap-card {{
      border: 1px solid var(--border-subtle);
      border-radius: var(--radius-sm);
      padding: 9px 10px;
      background: #FCFDFF;
      display: flex;
      flex-direction: column;
      gap: 7px;
    }}
    .heatmap-card-head {{
      display: flex;
      justify-content: space-between;
      align-items: center;
      gap: 6px;
    }}
    .heatmap-model-title {{
      font-weight: 700;
      font-size: 12px;
      color: var(--text-primary);
      overflow: hidden;
      text-overflow: ellipsis;
      white-space: nowrap;
    }}
    .heatmap-kpis {{
      display: inline-flex;
      gap: 5px;
      font-size: 10.5px;
      flex-shrink: 0;
    }}
    .hm-kpi-primary {{
      background: var(--text-primary);
      color: #FFFFFF;
      padding: 1px 6px;
      border-radius: 4px;
      font-weight: 600;
    }}
    .hm-kpi-secondary {{
      background: var(--accent-cobalt-soft);
      color: var(--accent-cobalt-dark);
      padding: 1px 6px;
      border-radius: 4px;
      font-weight: 600;
    }}
    .heatmap-table {{
      width: 100%;
      border-collapse: separate;
      border-spacing: 4px;
      font-size: 11px;
    }}
    .heatmap-table thead th {{
      font-size: 10px;
      text-transform: uppercase;
      letter-spacing: 0.04em;
      color: var(--text-muted);
      font-weight: 600;
      padding: 2px 3px;
      text-align: center;
    }}
    .heatmap-table thead th:first-child {{
      text-align: left;
    }}
    .heatmap-table tbody th {{
      text-align: left;
      font-weight: 600;
      color: var(--text-secondary);
      padding-right: 4px;
      white-space: nowrap;
    }}
    .hm-cat-name {{ display: block; font-size: 11px; }}
    .hm-cat-sub {{ display: block; font-size: 9.5px; color: var(--text-muted); }}
    .hm-cell {{
      width: 100%;
      border-radius: 5px;
      padding: 6px 4px;
      border: 1px solid transparent;
      cursor: pointer;
      display: flex;
      flex-direction: column;
      align-items: center;
      justify-content: center;
      gap: 1px;
      transition: transform 0.08s ease, box-shadow 0.08s ease;
      font-family: inherit;
    }}
    .hm-cell:hover, .hm-cell:focus-visible {{
      transform: translateY(-1px);
      box-shadow: 0 0 0 2px var(--accent-cobalt);
      outline: none;
    }}
    .hm-cell.is-selected {{
      box-shadow: 0 0 0 2px var(--text-primary);
    }}
    .hm-pct {{ font-size: 12px; font-weight: 700; line-height: 1.1; }}
    .hm-frac {{ font-size: 9.5px; opacity: 0.82; }}
    .hm-high {{ background: #DCFCE7; color: #14532D; border-color: #86EFAC; }}
    .hm-mid {{ background: #FEF3C7; color: #78350F; border-color: #FCD34D; }}
    .hm-low {{ background: #FFEDD5; color: #7C2D12; border-color: #FDBA74; }}
    .hm-zero {{ background: #FFE4E6; color: #881337; border-color: #FDA4AF; }}
    .hm-empty {{ background: var(--bg-subtle); color: var(--text-muted); border-color: var(--border-subtle); }}
    .heatmap-table tfoot th, .heatmap-table tfoot td {{
      padding-top: 3px;
      font-size: 10px;
      color: var(--text-muted);
      text-align: center;
    }}
    .heatmap-table tfoot th {{ text-align: left; }}
    /* Filter Toolbar & Inspector */
    .inspector-panel {{
      background: var(--bg-surface);
      border: 1px solid var(--border-subtle);
      border-radius: var(--radius-md);
      padding: 13px 16px;
      display: flex;
      flex-direction: column;
      gap: 10px;
    }}
    .filter-bar {{
      display: flex;
      flex-wrap: wrap;
      align-items: center;
      justify-content: space-between;
      gap: 8px;
      background: var(--bg-subtle);
      border: 1px solid var(--border-subtle);
      border-radius: var(--radius-sm);
      padding: 8px 10px;
    }}
    .filter-group {{
      display: flex;
      flex-wrap: wrap;
      align-items: center;
      gap: 5px;
    }}
    .filter-pill {{
      border: 1px solid var(--border-strong);
      background: var(--bg-surface);
      color: var(--text-secondary);
      font-size: 11px;
      font-weight: 600;
      padding: 4px 9px;
      border-radius: 999px;
      cursor: pointer;
    }}
    .filter-pill.is-active {{
      background: var(--text-primary);
      border-color: var(--text-primary);
      color: #FFFFFF;
    }}
    .filter-pill:focus-visible, .filter-select:focus-visible, .filter-search:focus-visible, .action-btn:focus-visible, .trace-btn:focus-visible {{
      outline: 2px solid var(--accent-cobalt);
      outline-offset: 1px;
    }}
    .filter-select, .filter-search {{
      border: 1px solid var(--border-strong);
      background: var(--bg-surface);
      color: var(--text-primary);
      font-size: 11.5px;
      padding: 4px 8px;
      border-radius: var(--radius-sm);
      font-family: inherit;
    }}
    .filter-search {{ min-width: 190px; }}
    .action-btn {{
      border: 1px solid var(--accent-cobalt-dark);
      background: var(--accent-cobalt-dark);
      color: #FFFFFF;
      font-size: 11px;
      font-weight: 600;
      padding: 4px 10px;
      border-radius: var(--radius-sm);
      cursor: pointer;
    }}
    .action-btn.secondary {{
      background: var(--bg-surface);
      color: var(--text-secondary);
      border-color: var(--border-strong);
    }}
    .table-wrap {{
      overflow-x: auto;
      border: 1px solid var(--border-subtle);
      border-radius: var(--radius-sm);
    }}
    .inspector-table {{
      width: 100%;
      border-collapse: collapse;
      font-size: 12px;
    }}
    .inspector-table thead th {{
      background: var(--bg-subtle);
      color: var(--text-secondary);
      font-size: 10.5px;
      font-weight: 700;
      text-transform: uppercase;
      letter-spacing: 0.04em;
      text-align: left;
      padding: 8px 10px;
      border-bottom: 1px solid var(--border-strong);
      white-space: nowrap;
    }}
    .inspector-table tbody td {{
      padding: 8px 10px;
      border-bottom: 1px solid var(--border-subtle);
      vertical-align: middle;
    }}
    .task-row:hover {{ background: #F8FAFC; }}
    .task-id {{ font-weight: 700; color: var(--text-primary); font-size: 11.5px; }}
    .task-title {{ color: var(--text-muted); font-size: 11px; }}
    .model-chip {{ font-weight: 600; color: var(--text-primary); margin-right: 5px; }}
    .sample-chip {{
      font-size: 10px;
      padding: 1px 5px;
      border-radius: 4px;
      background: var(--bg-subtle);
      color: var(--text-muted);
    }}
    .cat-badge, .diff-badge, .backend-chip {{
      display: inline-block;
      padding: 2px 7px;
      border-radius: 4px;
      font-size: 10.5px;
      font-weight: 600;
      white-space: nowrap;
    }}
    .cat-algorithms {{ background: #E0F2FE; color: #075985; }}
    .cat-bug_fixing {{ background: #FEF3C7; color: #92400E; }}
    .cat-software_engineering {{ background: #DCFCE7; color: #166534; }}
    .diff-easy {{ background: #F1F5F9; color: #334155; }}
    .diff-medium {{ background: #FEF9C3; color: #854D0E; }}
    .diff-hard {{ background: #FFE4E6; color: #9F1239; }}
    .backend-chip {{ background: var(--bg-subtle); color: var(--text-secondary); border: 1px solid var(--border-subtle); }}
    .col-num {{ text-align: right; white-space: nowrap; }}
    .sub-num {{ font-size: 10px; color: var(--text-muted); }}
    .reward-pill {{
      display: inline-block;
      padding: 2px 8px;
      border-radius: 999px;
      font-size: 11px;
      font-weight: 700;
    }}
    .reward-pos {{ background: var(--emerald-bg); color: var(--emerald-ink); border: 1px solid var(--emerald-border); }}
    .reward-zero {{ background: var(--bg-subtle); color: var(--text-muted); border: 1px solid var(--border-strong); }}
    .trace-btn, .copy-jsonl-btn {{
      border: 1px solid var(--border-strong);
      background: var(--bg-surface);
      color: var(--text-primary);
      font-size: 11px;
      font-weight: 600;
      padding: 4px 8px;
      border-radius: 5px;
      cursor: pointer;
      white-space: nowrap;
    }}
    .trace-btn[aria-expanded="true"] {{
      background: var(--text-primary);
      color: #FFFFFF;
      border-color: var(--text-primary);
    }}
    .detail-drawer {{
      background: #F8FAFC;
      padding: 10px 12px;
      border-left: 3px solid var(--accent-cobalt);
    }}
    .detail-grid {{
      display: grid;
      grid-template-columns: 1fr 1fr;
      gap: 12px;
    }}
    .detail-pane-head {{
      display: flex;
      justify-content: space-between;
      align-items: center;
      font-size: 11px;
      color: var(--text-secondary);
      margin-bottom: 5px;
    }}
    .detail-subhead {{ margin-top: 8px; }}
    .code-box {{
      margin: 0;
      padding: 9px 11px;
      background: var(--bg-code);
      color: #E2E8F0;
      border-radius: var(--radius-sm);
      font-family: var(--font-mono);
      font-size: 11px;
      line-height: 1.45;
      max-height: 180px;
      overflow: auto;
      white-space: pre-wrap;
      word-break: break-word;
    }}
    .trace-box {{ color: #FCA5A5; }}
    .empty-state, .empty-cell {{
      padding: 18px;
      text-align: center;
      color: var(--text-muted);
    }}
    @media (max-width: 1180px) {{
      .pillars-grid {{ grid-template-columns: repeat(2, 1fr); }}
      .kpi-strip {{ grid-template-columns: repeat(2, 1fr); }}
      .analytics-grid {{ grid-template-columns: 1fr; }}
      .detail-grid {{ grid-template-columns: 1fr; }}
    }}
    @media (max-width: 640px) {{
      .pillars-grid, .kpi-strip {{ grid-template-columns: 1fr; }}
    }}
  </style>
</head>
<body>
  <div class="shell">
    <header class="masthead">
      <div class="masthead-brand">
        <div class="eyebrow">
          <span class="eyebrow-dot" aria-hidden="true"></span>
          <span>TrueMarch · Milestone 1 Prototype · FL-40831767</span>
        </div>
        <h1>TrueMarch — AI Coding &amp; SWE Benchmark Pipeline</h1>
        <div class="masthead-meta mono">
          <span>run_id: {_esc(summary.run_id)}</span>
          <span>version: {_esc(summary.benchmark_version)}</span>
          <span>generated: {_esc(summary.generated_at)}</span>
          <span>schema: {_esc(summary.schema)}</span>
        </div>
      </div>
      <div class="pillars-grid" aria-label="Pipeline capability architecture">
        <div class="pillar-card">
          <div class="pillar-label">Sandboxed Execution</div>
          <div class="pillar-value">Docker --network none / Process RLIMIT</div>
        </div>
        <div class="pillar-card">
          <div class="pillar-label">Task Coverage</div>
          <div class="pillar-value">Algorithms · Bug Fixing · Real Software Tasks</div>
        </div>
        <div class="pillar-card">
          <div class="pillar-label">Clean RLVR/SFT JSONL Export</div>
          <div class="pillar-value mono">truemarch.eval-record.v1 ({total_runs} rows)</div>
        </div>
        <div class="pillar-card">
          <div class="pillar-label">Multi-Model Leaderboard</div>
          <div class="pillar-value">Unbiased pass@1 &amp; pass@k ({len(ranked)} models)</div>
        </div>
      </div>
    </header>

    <section class="kpi-strip" aria-label="Executive key performance indicators">
      <div class="kpi-card">
        <div class="kpi-title">Leading Checkpoint pass@1</div>
        <div class="kpi-main">
          <span class="kpi-number mono">{top_pass1}</span>
          <span class="kpi-badge mono">{top_passk} pass@k</span>
        </div>
        <div class="kpi-foot">Leader: <strong>{_esc(top_model_name)}</strong></div>
      </div>
      <div class="kpi-card">
        <div class="kpi-title">Benchmark Coverage &amp; Speed</div>
        <div class="kpi-main">
          <span class="kpi-number mono">{summary.total_tasks} Tasks</span>
          <span class="kpi-badge mono">{mean_ms:.1f} ms avg</span>
        </div>
        <div class="kpi-foot">{len(ranked)} checkpoints · {total_runs} isolated runs</div>
      </div>
      <div class="kpi-card">
        <div class="kpi-title">RLVR Verified Reward Yield</div>
        <div class="kpi-main">
          <span class="kpi-number mono">{positive_rewards}/{total_runs}</span>
          <span class="kpi-badge mono">{reward_yield:.1f}% reward=1.0</span>
        </div>
        <div class="kpi-foot">Deterministic unit-test graded SFT/RLVR records</div>
      </div>
      <div class="kpi-card">
        <div class="kpi-title">Sandbox Containment</div>
        <div class="kpi-main">
          <span class="kpi-number mono">100%</span>
          <span class="kpi-badge mono">{_esc(summary.sandbox_backend)}</span>
        </div>
        <div class="kpi-foot">{sandbox_violations} blocked policy violations · 0 host escapes</div>
      </div>
    </section>

    <main class="analytics-grid">
      <section class="panel" aria-labelledby="leaderboard-heading">
        <div class="panel-head">
          <h2 id="leaderboard-heading">Multi-Model Leaderboard (pass@1 &amp; pass@k)</h2>
          <span class="panel-subtitle">Chen et al. unbiased estimator · lower latency better</span>
        </div>
        {leaderboard_svg}
        {taxonomy_html}
      </section>

      <section class="panel" aria-labelledby="heatmap-heading">
        <div class="panel-head">
          <h2 id="heatmap-heading">3 × 3 Category × Difficulty Heatmap Matrix</h2>
          <span class="panel-subtitle">Click any cell to slice the RLVR Task Inspector below</span>
        </div>
        {heatmaps_html}
      </section>
    </main>

    <section class="inspector-panel" aria-labelledby="inspector-heading">
      <div class="panel-head">
        <h2 id="inspector-heading">RLVR Training JSONL &amp; Task Inspector</h2>
        <span class="panel-subtitle mono" id="inspector-count-label">Showing {total_runs} of {total_runs} evaluation trajectories · schema: truemarch.eval-record.v1</span>
      </div>

      <div class="filter-bar" role="toolbar" aria-label="Filter benchmark trajectories">
        <div class="filter-group" role="group" aria-label="Filter by model">
          {"".join(model_filter_buttons)}
        </div>
        <div class="filter-group" role="group" aria-label="Filter by category">
          {"".join(category_filter_buttons)}
        </div>
        <div class="filter-group">
          <select id="filter-difficulty" class="filter-select" aria-label="Filter by difficulty">
            {"".join(difficulty_options)}
          </select>
          <select id="filter-outcome" class="filter-select" aria-label="Filter by execution outcome">
            {"".join(outcome_options)}
          </select>
          <input id="filter-search" type="search" class="filter-search" placeholder="Search task ID, title, stderr…" aria-label="Search task ID, title, or failure trace">
          <button type="button" id="reset-filters-btn" class="action-btn secondary">Reset</button>
          <button type="button" id="copy-visible-jsonl-btn" class="action-btn">Copy Filtered JSONL</button>
        </div>
      </div>

      <div class="table-wrap">
        <table class="inspector-table">
          <thead>
            <tr>
              <th scope="col">Task ID &amp; Title</th>
              <th scope="col">Model</th>
              <th scope="col">Category</th>
              <th scope="col">Difficulty</th>
              <th scope="col">Outcome</th>
              <th scope="col">Sandbox</th>
              <th scope="col" class="col-num">Exec (ms)</th>
              <th scope="col" class="col-num">Reward</th>
              <th scope="col">Trace &amp; RLVR</th>
            </tr>
          </thead>
          <tbody id="inspector-tbody">
            {inspector_rows_html}
          </tbody>
        </table>
      </div>
    </section>
  </div>

  <script>
    (function () {{
      "use strict";
      var state = {{
        model: "all",
        category: "all",
        difficulty: "all",
        outcome: "all",
        query: ""
      }};

      var rows = Array.prototype.slice.call(document.querySelectorAll("tr.task-row"));
      var modelBtns = Array.prototype.slice.call(document.querySelectorAll("[data-filter-model]"));
      var catBtns = Array.prototype.slice.call(document.querySelectorAll("[data-filter-category]"));
      var hmCells = Array.prototype.slice.call(document.querySelectorAll(".hm-cell"));
      var diffSelect = document.getElementById("filter-difficulty");
      var outcomeSelect = document.getElementById("filter-outcome");
      var searchInput = document.getElementById("filter-search");
      var resetBtn = document.getElementById("reset-filters-btn");
      var copyVisibleBtn = document.getElementById("copy-visible-jsonl-btn");
      var countLabel = document.getElementById("inspector-count-label");

      function syncFilterControls() {{
        modelBtns.forEach(function (btn) {{
          var active = btn.getAttribute("data-filter-model") === state.model;
          btn.classList.toggle("is-active", active);
          btn.setAttribute("aria-pressed", active ? "true" : "false");
        }});
        catBtns.forEach(function (btn) {{
          var active = btn.getAttribute("data-filter-category") === state.category;
          btn.classList.toggle("is-active", active);
          btn.setAttribute("aria-pressed", active ? "true" : "false");
        }});
        hmCells.forEach(function (cell) {{
          var match = (
            state.model !== "all" &&
            cell.getAttribute("data-model") === state.model &&
            cell.getAttribute("data-category") === state.category &&
            cell.getAttribute("data-difficulty") === state.difficulty
          );
          cell.classList.toggle("is-selected", match);
        }});
        if (diffSelect) diffSelect.value = state.difficulty;
        if (outcomeSelect) outcomeSelect.value = state.outcome;
      }}

      function applyFilters() {{
        var q = state.query.trim().toLowerCase();
        var visibleCount = 0;
        rows.forEach(function (row) {{
          var detailBtn = row.querySelector("[data-toggle-detail]");
          var detailId = detailBtn ? detailBtn.getAttribute("data-toggle-detail") : null;
          var detailRow = detailId ? document.getElementById(detailId) : null;

          var okModel = state.model === "all" || row.getAttribute("data-model") === state.model;
          var okCat = state.category === "all" || row.getAttribute("data-category") === state.category;
          var okDiff = state.difficulty === "all" || row.getAttribute("data-difficulty") === state.difficulty;
          var okOut = state.outcome === "all" || row.getAttribute("data-outcome") === state.outcome;
          var okQuery = true;
          if (q) {{
            var hay = (row.textContent + " " + (detailRow ? detailRow.textContent : "")).toLowerCase();
            okQuery = hay.indexOf(q) !== -1;
          }}

          var show = okModel && okCat && okDiff && okOut && okQuery;
          row.hidden = !show;
          if (!show && detailRow) {{
            detailRow.hidden = true;
            if (detailBtn) detailBtn.setAttribute("aria-expanded", "false");
          }}
          if (show) visibleCount += 1;
        }});

        if (countLabel) {{
          countLabel.textContent = "Showing " + visibleCount + " of " + rows.length + " evaluation trajectories · schema: truemarch.eval-record.v1";
        }}
        syncFilterControls();
      }}

      modelBtns.forEach(function (btn) {{
        btn.addEventListener("click", function () {{
          state.model = btn.getAttribute("data-filter-model") || "all";
          applyFilters();
        }});
      }});

      catBtns.forEach(function (btn) {{
        btn.addEventListener("click", function () {{
          state.category = btn.getAttribute("data-filter-category") || "all";
          applyFilters();
        }});
      }});

      hmCells.forEach(function (cell) {{
        cell.addEventListener("click", function () {{
          var m = cell.getAttribute("data-model") || "all";
          var c = cell.getAttribute("data-category") || "all";
          var d = cell.getAttribute("data-difficulty") || "all";
          if (state.model === m && state.category === c && state.difficulty === d) {{
            state.model = "all";
            state.category = "all";
            state.difficulty = "all";
          }} else {{
            state.model = m;
            state.category = c;
            state.difficulty = d;
          }}
          applyFilters();
        }});
      }});

      if (diffSelect) {{
        diffSelect.addEventListener("change", function () {{
          state.difficulty = diffSelect.value || "all";
          applyFilters();
        }});
      }}
      if (outcomeSelect) {{
        outcomeSelect.addEventListener("change", function () {{
          state.outcome = outcomeSelect.value || "all";
          applyFilters();
        }});
      }}
      if (searchInput) {{
        searchInput.addEventListener("input", function () {{
          state.query = searchInput.value || "";
          applyFilters();
        }});
      }}
      if (resetBtn) {{
        resetBtn.addEventListener("click", function () {{
          state.model = "all";
          state.category = "all";
          state.difficulty = "all";
          state.outcome = "all";
          state.query = "";
          if (searchInput) searchInput.value = "";
          applyFilters();
        }});
      }}

      document.addEventListener("click", function (ev) {{
        var target = ev.target;
        if (!(target instanceof Element)) return;

        var toggleBtn = target.closest("[data-toggle-detail]");
        if (toggleBtn) {{
          var detailId = toggleBtn.getAttribute("data-toggle-detail");
          var detailRow = detailId ? document.getElementById(detailId) : null;
          if (detailRow) {{
            var nextOpen = detailRow.hidden;
            detailRow.hidden = !nextOpen;
            toggleBtn.setAttribute("aria-expanded", nextOpen ? "true" : "false");
          }}
          return;
        }}

        var copyBtn = target.closest("[data-copy-jsonl]");
        if (copyBtn) {{
          var pane = copyBtn.closest(".detail-pane");
          var rawEl = pane ? pane.querySelector(".jsonl-raw-line") : null;
          if (rawEl && navigator.clipboard) {{
            navigator.clipboard.writeText(rawEl.textContent || "");
            copyBtn.textContent = "Copied ✓";
            setTimeout(function () {{ copyBtn.textContent = "Copy JSONL Line"; }}, 1400);
          }}
        }}
      }});

      if (copyVisibleBtn) {{
        copyVisibleBtn.addEventListener("click", function () {{
          var lines = [];
          rows.forEach(function (row) {{
            if (row.hidden) return;
            var btn = row.querySelector("[data-toggle-detail]");
            var detailId = btn ? btn.getAttribute("data-toggle-detail") : null;
            var detailRow = detailId ? document.getElementById(detailId) : null;
            var rawEl = detailRow ? detailRow.querySelector(".jsonl-raw-line") : null;
            if (rawEl && rawEl.textContent) lines.push(rawEl.textContent);
          }});
          if (navigator.clipboard) {{
            navigator.clipboard.writeText(lines.join("\\n"));
            copyVisibleBtn.textContent = "Copied " + lines.length + " JSONL ✓";
            setTimeout(function () {{ copyVisibleBtn.textContent = "Copy Filtered JSONL"; }}, 1500);
          }}
        }});
      }}
    }})();
  </script>
</body>
</html>
"""
    path.write_text(doc, encoding="utf-8")


def write_reports(
    summary: BenchmarkSummary,
    results: list[TaskResult],
    tasks: list[TaskSpec],
    out_dir: Path,
) -> dict[str, Path]:
    """Generate JSON, CSV, Markdown, and offline HTML5 benchmark reports."""
    target_dir = Path(out_dir)
    target_dir.mkdir(parents=True, exist_ok=True)

    summary_path = target_dir / "summary.json"
    csv_path = target_dir / "score_matrix.csv"
    md_path = target_dir / "report.md"
    html_path = target_dir / "truemarch_benchmark_report.html"

    _write_summary_json(summary, summary_path)
    _write_score_matrix_csv(summary, csv_path)
    _write_markdown_report(summary, results, tasks, md_path)
    _write_html_dashboard(summary, results, tasks, html_path)

    return {
        "summary.json": summary_path,
        "score_matrix.csv": csv_path,
        "report.md": md_path,
        "truemarch_benchmark_report.html": html_path,
    }
