# Post-Training Integration Guide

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
