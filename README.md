# TrueMarch AI Coding & SWE Benchmark Pipeline (Milestone 1 Prototype)

A zero-dependency Python 3.11+ evaluation and RLVR/SFT training-data pipeline purpose-built for **TrueMarch** to benchmark and post-train code generation models across **algorithmic problems**, **multi-file bug fixing**, and **real software engineering tasks**.

![TrueMarch Benchmark Executive Report Preview](docs/prototype_preview.png)

## Architecture Highlights

1. **Balanced `3 × 3` Challenge Matrix (`challenges/*.json`):**
   - **Categories:** `algorithms` (HumanEval+ style), `bug_fixing` (patch & regression diagnosis over starter codebases), and `software_engineering` (multi-file systems with helper modules).
   - **Difficulty Tiers:** `easy`, `medium`, and `hard`, with hidden deterministic `unittest` suites, passing `reference_solution`s, and realistic `buggy_baseline` negative controls.
   - Scales cleanly from the 12-task working prototype to 50+ Milestone 1 tasks and 250+ continuous post-training tasks by adding validated JSON specs to `challenges/`.

2. **Hardened Dual-Mode Sandbox (`Dockerfile.sandbox` & `benchmark/sandbox.py`):**
   - **Container Mode (`--docker`):** Non-root `65534:65534` image run under `--network none --read-only --tmpfs /work:rw,noexec,nosuid,size=64m --pids-limit 64 --memory 256m --cpus 1.0 --cap-drop ALL --security-opt no-new-privileges`.
   - **Local Process-Group Fallback:** Isolated `0700` scratch workspace, stripped environment, AST syscall pre-screen, `RLIMIT_CPU` bounds, and `SIGKILL` process-group reaping on timeout.

3. **Pluggable Model Providers & Unbiased `pass@k` (`benchmark/runner.py`):**
   - Built-in adapters for **OpenAI / vLLM / SGLang** (`openai:<model>`, `vllm:<model>`), **Anthropic** (`anthropic:<model>`), and deterministic **offline calibration profiles** (`reference-oracle`, `frontier-v2-checkpoint`, `base-sft-v1`) so CI and report pipelines verify in seconds with zero API keys.
   - Computes exact Chen et al. unbiased `pass@k` alongside failure-mode taxonomy (`passed`, `assertion_failed`, `syntax_error`, `runtime_error`, `timeout`, `sandbox_violation`).

4. **Training-Ready RLVR / SFT JSONL & Executive Reports (`benchmark/report.py`):**
   - Emits `training_eval_records.jsonl` (`schema: truemarch.eval-record.v1`) with SHA-256 prompt/completion digests, scalar `reward` (`1.0` / `0.0`), test counts, runtime ms, and structured failure traces ready for GRPO/RLVR or rejection-sampled SFT.
   - Generates `truemarch_benchmark_report.html` (self-contained interactive report), `score_matrix.csv`, `report.md`, and `summary.json`.

## Quickstart

```bash
# 1. Inspect the 12-task prototype suite
python3 -m benchmark.cli list

# 2. Run the full offline calibration benchmark (3 model profiles x 12 tasks)
python3 -m benchmark.cli run --out ./out_demo

# 3. Evaluate a live vLLM, OpenAI, or Anthropic model checkpoint
OPENAI_API_KEY=... python3 -m benchmark.cli run --models openai:gpt-4.1,vllm:truemarch-coder-7b --docker --out ./out_live

# 4. Run the deterministic test suite (sandbox, challenge verification, and report generation)
python3 -m unittest discover -s tests -v
```
