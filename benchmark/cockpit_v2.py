"""Add training-export evidence and full code inspection to the base reports."""

from collections import defaultdict
from html import escape
import json
from pathlib import Path
from typing import Any

from benchmark.types import BenchmarkSummary, TaskResult, TaskSpec


_STYLE = """<style>
.tm-v2 { margin-block: 1.5rem; }
.tm-v2 h2 { margin-bottom: .85rem; }
.tm-v2-cards {
  display: grid;
  grid-template-columns: repeat(auto-fit, minmax(min(100%, 13rem), 1fr));
  gap: .75rem;
  margin-bottom: .9rem;
}
.tm-v2-card, .tm-v2-table {
  border: 1px solid color-mix(in srgb, currentColor 20%, transparent);
  border-radius: .75rem;
  background: color-mix(in srgb, currentColor 4%, transparent);
  padding: .85rem;
}
.tm-v2-card h3 { margin: 0 0 .4rem; font-size: .9rem; }
.tm-v2-card p { margin: .25rem 0; }
.tm-v2-number { font-size: 1.55rem; font-weight: 700; font-variant-numeric: tabular-nums; }
.tm-v2-card code { overflow-wrap: anywhere; font-size: .78rem; }
.tm-v2-table { overflow-x: auto; }
.tm-v2-table table { width: 100%; border-collapse: collapse; }
.tm-v2-table caption { text-align: left; font-weight: 700; padding-bottom: .35rem; }
.tm-v2-table th, .tm-v2-table td {
  text-align: left;
  padding: .35rem .65rem .35rem 0;
  border-bottom: 1px solid color-mix(in srgb, currentColor 13%, transparent);
}
.tm-v2-table td progress { width: clamp(3rem, 12vw, 10rem); vertical-align: middle; }
.tm-v2-dense { accent-color: #378a78; }
.tm-v2-binary { accent-color: #6c83ca; }
.tm-v2-badge { display: inline-block; border-radius: .45rem; padding: .12rem .4rem; }
.tm-v2-badge { background: color-mix(in srgb, currentColor 12%, transparent); }
.tm-v2-generated { margin-top: .6rem; }
.tm-v2-generated .code-box { max-height: 28rem; overflow: auto; white-space: pre; }
</style>"""

_INSPECTOR = """<script>
(() => {
  const codeMap = JSON.parse(document.getElementById("truemarch-v2-code-map").textContent);
  function enhance(button) {
    const row = button.closest(".task-row");
    const detail = document.getElementById(button.getAttribute("data-toggle-detail"));
    const pane = detail?.querySelector(".detail-pane");
    if (!row || !pane || detail.hidden || pane.querySelector(".tm-v2-generated")) return;
    const task = row.querySelector(".task-id")?.textContent;
    const sample = row.querySelector(".sample-chip")?.textContent.trim().slice(1);
    const record = codeMap[row.dataset.model + "::" + task + "::" + sample];
    if (!record) return;

    const section = document.createElement("div");
    section.className = "tm-v2-generated";
    const heading = document.createElement("div");
    heading.className = "detail-pane-head detail-subhead";
    const title = document.createElement("strong");
    title.textContent = "Generated Python Solution (" + record.entry_file + ")";
    const pill = document.createElement("span");
    pill.className = "tm-v2-badge mono";
    pill.textContent = "Dense Partial Test Score · " + record.passed_tests + " / "
      + record.tests_run + " · " + (100 * record.dense_reward).toFixed(1) + "% reward";
    heading.append(title, pill);
    const pre = document.createElement("pre");
    pre.className = "code-box";
    const code = document.createElement("code");
    code.className = "language-python";
    code.textContent = record.generated_code;
    pre.append(code);
    section.append(heading, pre);

    const oldHeading = pane.querySelector(".detail-subhead");
    if (oldHeading?.nextElementSibling?.matches("pre")) {
      oldHeading.nextElementSibling.remove();
      oldHeading.remove();
    }
    pane.append(section);
  }

  document.addEventListener("click", (event) => {
    const button = event.target.closest?.("[data-toggle-detail]");
    if (button) enhance(button);
  });
  document.querySelectorAll("[data-toggle-detail]").forEach(enhance);
})();
</script>"""


def _discover(out_dir: Path, filename: str, value: dict[str, Any] | None) -> dict[str, Any]:
    if value is not None:
        return value
    path = out_dir / filename
    if path.exists():
        return json.loads(path.read_text(encoding="utf-8"))
    return {}


def _passed_tests(result: TaskResult) -> int:
    return max(0, result.tests_run - result.tests_failed)


def _dense_reward(result: TaskResult) -> float:
    if result.passed:
        return 1.0
    if result.tests_run > 0:
        return 0.5 * _passed_tests(result) / result.tests_run
    return 0.0


def _model_scores(
    summary: BenchmarkSummary, results: list[TaskResult], manifest: dict[str, Any]
) -> list[tuple[str, float, float]]:
    by_model = defaultdict(list)
    for result in results:
        by_model[result.model_id].append(result)

    binary_by_model = {model.model_id: model.pass_at_1 for model in summary.models}
    dense_by_model = manifest.get("dense_reward_by_model") or {}
    manifest_models = manifest.get("per_model") or {}
    scores = []
    for model_id in sorted(binary_by_model.keys() | by_model.keys()):
        samples = by_model[model_id]
        binary = binary_by_model.get(model_id)
        if binary is None:
            binary = sum(sample.passed for sample in samples) / len(samples)
        dense = dense_by_model.get(model_id)
        if dense is None and isinstance(manifest_models, dict):
            metrics = manifest_models.get(model_id) or {}
            if isinstance(metrics, dict):
                dense = metrics.get(
                    "avg_dense_reward",
                    metrics.get("dense_test_reward", metrics.get("mean_dense_reward")),
                )
        if dense is None:
            dense = sum(_dense_reward(sample) for sample in samples) / len(samples) if samples else 0.0
        scores.append((model_id, float(dense), float(binary)))
    return scores


def _upsert_block(document: str, label: str, block: str, before: str = "") -> str:
    start, end = f"<!-- {label}_START -->", f"<!-- {label}_END -->"
    wrapped = f"{start}\n{block}\n{end}"
    prefix, marker, tail = document.partition(start)
    if marker:
        _, closing_marker, suffix = tail.partition(end)
        if not closing_marker:
            raise ValueError(f"Missing block end marker {end}")
        return prefix + wrapped + suffix
    if before and before in document:
        return document.replace(before, wrapped + "\n" + before, 1)
    return document.rstrip() + "\n\n" + wrapped + "\n"


def _display(value: Any) -> str:
    return "Unavailable" if value is None else str(value)


def _violations(audit: dict[str, Any]) -> Any:
    for key in (
        "sandbox_policy_violations",
        "forbidden_stdlib_violation_count",
        "forbidden_stdlib_violations",
        "stdlib_violations",
    ):
        if key in audit:
            value = audit[key]
            return len(value) if isinstance(value, (list, dict)) else value
    return None


def _export_cards(manifest: dict[str, Any]) -> list[tuple[str, Any, str, str]]:
    return [
        ("RLVR / GRPO Rollouts", manifest.get("rlvr_rollout_count"),
         "Rollouts", "truemarch.rlvr-grpo.v1"),
        ("DPO Preference Pairs", manifest.get("dpo_pair_count"),
         f"Pairs · tasks covered {_display(manifest.get('dpo_tasks_covered'))}", "truemarch.dpo-pair.v1"),
        ("SFT Gold Trajectories", manifest.get("sft_gold_count"),
         f"AST-deduplicated passes · tasks covered {_display(manifest.get('sft_tasks_covered'))}",
         "truemarch.sft-gold.v1"),
    ]


def _assurance_rows(summary: BenchmarkSummary, audit: dict[str, Any]) -> list[tuple[str, Any]]:
    return [
        ("Tasks with unique SHA-256 prompts and tests", audit.get("total_tasks")),
        ("Max pairwise AST Jaccard", audit.get("max_pairwise_ast_jaccard")),
        ("Forbidden stdlib violations", _violations(audit)),
        ("Sandbox backend", summary.sandbox_backend),
    ]


def _dashboard(
    cards: list[tuple[str, Any, str, str]],
    assurance: list[tuple[str, Any]],
    scores: list[tuple[str, float, float]],
) -> str:
    cards_html = "\n".join(
        f'<article class="tm-v2-card"><h3>{title}</h3>'
        f'<p class="tm-v2-number">{escape(_display(count))}</p>'
        f'<p>{escape(detail)}</p><code>{schema}</code></article>'
        for title, count, detail, schema in cards
    )
    audit_html = "\n".join(
        f'<p>{label} <span class="tm-v2-badge mono">{escape(_display(value))}</span></p>'
        for label, value in assurance
    )
    score_rows = []
    for model, dense, binary in scores:
        score_rows.append(
            f'<tr><th scope="row">{escape(model)}</th>'
            f'<td><progress class="tm-v2-dense" aria-label="Dense test reward" '
            f'max="1" value="{dense:.6f}"></progress> {dense:.1%}</td>'
            f'<td><progress class="tm-v2-binary" aria-label="Binary pass at one" '
            f'max="1" value="{binary:.6f}"></progress> {binary:.1%}</td></tr>'
        )
    rows = "\n".join(score_rows) or '<tr><td colspan="3">No model samples</td></tr>'
    return f"""<section class="tm-v2" aria-labelledby="tm-v2-heading">
<h2 id="tm-v2-heading">Post-Training Data Factory &amp; Anti-Contamination Assurance</h2>
<div class="tm-v2-cards">
{cards_html}
<article class="tm-v2-card"><h3>Anti-Contamination &amp; Sandbox Proof</h3>
{audit_html}
</article></div>
<div class="tm-v2-table"><table>
<caption>Model reward comparison</caption>
<thead><tr><th scope="col">Model</th><th scope="col">Dense Test Reward</th>
<th scope="col">Binary Pass@1</th></tr></thead>
<tbody>{rows}</tbody></table></div>
</section>"""


def _code_payload(results: list[TaskResult], tasks: list[TaskSpec]) -> str:
    files = {task.task_id: task.entry_file for task in tasks}
    payload = {
        f"{result.model_id}::{result.task_id}::{result.sample_index}": {
            "generated_code": result.generated_code,
            "entry_file": files.get(result.task_id, "solution.py"),
            "passed_tests": _passed_tests(result),
            "tests_run": result.tests_run,
            "dense_reward": _dense_reward(result),
        }
        for result in results
    }
    data = json.dumps(payload, separators=(",", ":")).replace("<", r"\u003c")
    return f'<script id="truemarch-v2-code-map" type="application/json">{data}</script>\n{_INSPECTOR}'


def _markdown_cell(value: Any) -> str:
    return escape(_display(value)).replace("\n", " ").replace("|", "&#124;")


def enhance_reports_v2(
    out_dir: Path,
    summary: BenchmarkSummary,
    results: list[TaskResult],
    tasks: list[TaskSpec],
    *,
    post_training_manifest: dict[str, Any] | None = None,
    contamination_audit: dict[str, Any] | None = None,
) -> dict[str, Path]:
    """Enhance the two existing reports and write the training integration guide."""
    manifest = _discover(out_dir, "post_training_manifest.json", post_training_manifest)
    audit = _discover(out_dir, "contamination_audit.json", contamination_audit)
    cards = _export_cards(manifest)
    assurance = _assurance_rows(summary, audit)
    scores = _model_scores(summary, results, manifest)

    html_path = out_dir / "truemarch_benchmark_report.html"
    md_path = out_dir / "report.md"
    guide_path = out_dir / "POST_TRAINING_GUIDE.md"
    html = html_path.read_text(encoding="utf-8")
    markdown = md_path.read_text(encoding="utf-8")
    anchor = next(
        (tag for tag in ('<main class="analytics-grid">', '<section class="inspector-panel"') if tag in html),
        "</body>",
    )
    html = _upsert_block(html, "TRUEMARCH_V2_STYLE", _STYLE, "</head>")
    html = _upsert_block(html, "TRUEMARCH_V2", _dashboard(cards, assurance, scores), anchor)
    html = _upsert_block(html, "TRUEMARCH_V2_CODE", _code_payload(results, tasks), "</body>")

    table = [
        "## Post-Training Exports & Contamination Audit",
        "",
        "| Evidence | Count or value | Detail |",
        "| --- | ---: | --- |",
    ]
    for title, count, detail, schema in cards:
        table.append(f"| {title} | {_markdown_cell(count)} | {_markdown_cell(detail)} · `{schema}` |")
    for label, value in assurance:
        table.append(f"| {label} | {_markdown_cell(value)} | |")
    markdown = _upsert_block(markdown, "TRUEMARCH_V2", "\n".join(table))

    html_path.write_text(html, encoding="utf-8")
    md_path.write_text(markdown, encoding="utf-8")
    guide_path.write_text(_GUIDE, encoding="utf-8")
    return {path.name: path for path in (html_path, md_path, guide_path)}


_GUIDE = r"""# Post-Training Integration Guide

Run from the benchmark checkout. Use a separate Python environment for each
training stack. Set EXPORTS to the report directory and MODEL to a local causal
language model with a compatible tokenizer. Install Hugging Face Datasets for
the preparation step. The training launchers assume CUDA workers with access to
the prepared data and the same benchmark catalog.

## Prepare the datasets

```sh
export EXPORTS=/path/to/benchmark/report
export MODEL=/path/to/local/model
python - <<'DATA'
import json
import os
from pathlib import Path

from datasets import Dataset

source = Path(os.environ["EXPORTS"])
ready = Path("ready")
ready.mkdir(exist_ok=True)


def read(name):
    return [json.loads(line) for line in (source / name).read_text().splitlines() if line.strip()]


def text(value):
    if isinstance(value, str):
        return value
    if isinstance(value, list):
        return text(value[-1])
    for key in ("completion", "generated_code", "code", "content", "text", "response"):
        if key in value:
            return text(value[key])
    raise ValueError(f"No text field found in {list(value)}")


def dump(name, rows):
    with (ready / name).open("w", encoding="utf-8") as output:
        for row in rows:
            output.write(json.dumps(row, ensure_ascii=False) + "\n")


rollouts = read("rlvr_grpo_rollouts.jsonl")
pairs = read("dpo_preference_pairs.jsonl")
gold = read("sft_gold_trajectories.jsonl")
prompts = {row["task_id"]: text(row.get("prompt") or row["user_prompt"]) for row in rollouts}


def prompt(row):
    if "prompt" in row:
        return text(row["prompt"])
    for message in row.get("messages", []):
        if message["role"] == "user":
            return text(message)
    return prompts[row["task_id"]]


sft = [
    {"prompt": prompt(row), "completion": text(row.get("messages") or row)}
    for row in gold
]
dump("sft.jsonl", sft)
dump("dpo.jsonl", (
    {"prompt": prompt(row), "chosen": text(row["chosen"]), "rejected": text(row["rejected"])}
    for row in pairs
))
grpo = [{"task_id": task, "prompt": value} for task, value in sorted(prompts.items())]
dump("grpo.jsonl", grpo)
if sft:
    Dataset.from_list(sft).to_parquet(str(ready / "sft.parquet"))
if grpo:
    Dataset.from_list([
        {
            "data_source": "truemarch",
            "prompt": [{"role": "user", "content": row["prompt"]}],
            "ability": "code",
            "reward_model": {"style": "rule", "ground_truth": row["task_id"]},
            "extra_info": {"index": index},
        }
        for index, row in enumerate(grpo)
    ]).to_parquet(str(ready / "grpo.parquet"))
DATA
```

Use a nonempty export for the selected trainer. The recorded RLVR rewards score
the saved completions. Online GRPO generates fresh completions and scores them
again with the matching task's tests.

## Reward callback for online GRPO

Save this as reward_tm.py in the checkout. Run candidate execution inside a
dedicated isolated worker with the sandbox Docker backend available. The reward
expects a raw Python completion. Use the same checkout and catalog on each
worker.

```python
from functools import lru_cache

from benchmark.loader import load_tasks
from benchmark.sandbox import execute_task_sample


@lru_cache(maxsize=1)
def catalog():
    return {task.task_id: task for task in load_tasks()}


def grade(task_id, code):
    result = execute_task_sample(catalog()[task_id], code, prefer_docker=True)
    if result.outcome == "passed":
        return 1.0
    if not result.tests_run:
        return 0.0
    return 0.5 * max(0, result.tests_run - result.tests_failed) / result.tests_run


def trl_reward(completions, task_id, **kwargs):
    return [
        grade(task, value if isinstance(value, str) else value[-1]["content"])
        for task, value in zip(task_id, completions, strict=True)
    ]


def reward_func(queries, prompts, labels):
    import torch

    scores = torch.tensor([
        grade(task, query[len(prompt):]) if query.startswith(prompt) else 0.0
        for query, prompt, task in zip(queries, prompts, labels, strict=True)
    ], dtype=torch.float32)
    return {"rewards": scores, "scores": scores, "extra_logs": {}}


def compute_score(data_source, solution_str, ground_truth, extra_info=None, **kwargs):
    return grade(ground_truth, solution_str)
```

## Hugging Face TRL

Set MODE to sft, dpo or grpo to load the matching export into SFTTrainer,
DPOTrainer or GRPOTrainer. The small GRPO batch uses two fresh generations per
prompt.

```sh
MODE=sft python - <<'TRAIN'
import os

from datasets import load_dataset
from trl import DPOConfig, DPOTrainer, GRPOConfig, GRPOTrainer, SFTConfig, SFTTrainer

mode = os.environ["MODE"]
model = os.environ["MODEL"]
data = load_dataset("json", data_files=f"ready/{mode}.jsonl", split="train")
output = f"runs/trl-{mode}"

if mode == "sft":
    trainer = SFTTrainer(model=model, args=SFTConfig(output_dir=output), train_dataset=data)
elif mode == "dpo":
    trainer = DPOTrainer(model=model, args=DPOConfig(output_dir=output), train_dataset=data)
elif mode == "grpo":
    from reward_tm import trl_reward
    options = GRPOConfig(output_dir=output, num_generations=2, per_device_train_batch_size=2)
    trainer = GRPOTrainer(model=model, args=options, reward_funcs=trl_reward, train_dataset=data)
else:
    raise ValueError(mode)
trainer.train()
TRAIN
```

## OpenRLHF

Pass the prepared field names explicitly to the DeepSpeed launchers.

```sh
deepspeed --module openrlhf.cli.train_sft \
  --pretrain "$MODEL" --dataset "$PWD/ready/sft.jsonl" \
  --input_key prompt --output_key completion --save_path runs/openrlhf-sft \
  --train_batch_size 2 --micro_train_batch_size 1 --zero_stage 2 --bf16

deepspeed --module openrlhf.cli.train_dpo \
  --pretrain "$MODEL" --dataset "$PWD/ready/dpo.jsonl" \
  --prompt_key prompt --chosen_key chosen --rejected_key rejected \
  --save_path runs/openrlhf-dpo --train_batch_size 2 \
  --micro_train_batch_size 1 --zero_stage 2 --bf16
```

In an OpenRLHF Ray job using Python reward callbacks, add the following
arguments to the installed train_ppo_ray launcher. Use that environment's
Ray placement and vLLM settings for the available workers.

```sh
python -m openrlhf.cli.train_ppo_ray \
  --pretrain "$MODEL" --prompt_data "$PWD/ready/grpo.jsonl" \
  --input_key prompt --label_key task_id \
  --remote_rm_url "$PWD/reward_tm.py" \
  --advantage_estimator group_norm --n_samples_per_prompt 2 \
  --actor_num_nodes 1 --actor_num_gpus_per_node 1 \
  --ref_num_nodes 1 --ref_num_gpus_per_node 1 \
  --rollout_batch_size 2 --train_batch_size 2 \
  --micro_rollout_batch_size 1 --micro_train_batch_size 1 \
  --save_path runs/openrlhf-grpo --bf16
```

## Verl

The generated GRPO Parquet provides the chat prompt and rule-reward columns.
This one-GPU vLLM example uses the same data to check the training and validation
loaders. Set data.val_files to held-out prompts for a real evaluation.

```sh
python -m verl.trainer.main_ppo \
  algorithm.adv_estimator=grpo \
  data.train_files="$PWD/ready/grpo.parquet" data.val_files="$PWD/ready/grpo.parquet" \
  data.train_batch_size=2 actor_rollout_ref.model.path="$MODEL" \
  actor_rollout_ref.actor.ppo_mini_batch_size=2 \
  actor_rollout_ref.actor.ppo_micro_batch_size_per_gpu=1 \
  actor_rollout_ref.rollout.name=vllm actor_rollout_ref.rollout.n=2 \
  actor_rollout_ref.rollout.tensor_model_parallel_size=1 \
  actor_rollout_ref.rollout.log_prob_micro_batch_size_per_gpu=1 \
  actor_rollout_ref.ref.log_prob_micro_batch_size_per_gpu=1 \
  custom_reward_function.path="$PWD/reward_tm.py" custom_reward_function.name=compute_score \
  trainer.logger='[console]' trainer.nnodes=1 trainer.n_gpus_per_node=1 trainer.total_epochs=1
```

For the Verl FSDP SFT runner, use the SFT Parquet and point the response key
at the normalized completion column. Use the DPO export with TRL or OpenRLHF.

```sh
torchrun --standalone --nnodes=1 --nproc-per-node=1 -m verl.trainer.fsdp_sft_trainer \
  data.train_files="$PWD/ready/sft.parquet" data.val_files="$PWD/ready/sft.parquet" \
  data.prompt_key=prompt data.response_key=completion data.train_batch_size=2 \
  data.micro_batch_size_per_gpu=1 model.partial_pretrain="$MODEL" \
  trainer.default_local_dir="$PWD/runs/verl-sft" trainer.total_epochs=1
```
"""
