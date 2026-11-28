# TrueMarch AI Coding & SWE Benchmark Pipeline (Full 50-Task Suite + RLVR / DPO Post-Training Factory)

A zero-dependency Python 3.12 evaluation and post-training data pipeline built for **TrueMarch** to benchmark and train code generation models across **algorithmic problem solving**, **bug fixing**, and **multi-file software engineering** inside hardened `--network none` Docker sandboxes.

![TrueMarch 50-Task Live Docker Benchmark Report Preview](docs/prototype_preview.png)

## Verified Live Run Summary (`tm-20261128T102212Z-530307f7`)

Executed **150 live evaluations** across all **50 verified coding challenges** (`863` hidden `unittest` assertions) inside kernel-isolated `docker-isolated` (`truemarch-sandbox:py312`, `--network none --read-only --pids-limit 64 --memory 256m --cpus 1.0 --cap-drop ALL --security-opt no-new-privileges --user 65534:65534`) comparing two frontier models against a local 26B open-weights model:

| Rank | Live Model | Overall `pass@1` | Dense Test Reward | Algorithms (`18`) | Bug Fixing (`16`) | Multi-File SWE (`16`) | Avg Docker Time |
| ---: | :--- | ---: | ---: | ---: | ---: | ---: | ---: |
| 1 | `codex-cli:gpt-6.2-sol` | **100.0%** (`50/50`) | **100.0%** | 100.0% (`18/18`) | 100.0% (`16/16`) | 100.0% (`16/16`) | `402.4 ms` |
| 2 | `claude-cli:claude-opus-5-5` | **98.0%** (`49/50`) | **98.9%** | 94.4% (`17/18`) | 100.0% (`16/16`) | 100.0% (`16/16`) | `410.0 ms` |
| 3 | `ollama:gemma4:26b` *(local 26B)* | **50.0%** (`25/50`) | **61.3%** | 66.7% (`12/18`) | 56.2% (`9/16`) | 25.0% (`4/16`) | `358.1 ms` |

### Why This Separates Frontier from Open-Weights Models
- Single-file `algorithms` tasks alone overestimate `gemma4:26b` at `66.7%`, whereas multi-file `software_engineering` tasks expose a sharp drop to `25.0%` (`0/5` on Hard SWE tasks: SQLite DAG migrator, cost-based query optimizer, watermarked time-series rollups, and deterministic workflow replay).
- **Dense partial test-pass reward shaping (`61.3%` vs `50.0%` binary)** gives RLVR / GRPO trainers smooth gradient signal on partially passing implementations instead of collapsing partial progress to `0.0`.

## Architecture & Over-Delivered Post-Training Capabilities

1. **Full 50-Challenge Suite + Anti-Contamination Auditor (`challenges/*.json`, `benchmark/contamination.py`):**
   - `18` `algorithms` (`6` easy, `6` medium, `6` hard), `16` `bug_fixing` (`5` easy, `6` medium, `5` hard), and `16` multi-file `software_engineering` (`6` easy, `5` medium, `5` hard) tasks.
   - Every task ships with a passing `reference_solution`, a failing `buggy_baseline` negative control, and deterministic `unittest` suites (`17.26` average assertions per task).
   - Automated AST shingle clone & SHA-256 uniqueness audit (`sample_run/contamination_audit.json`): `50/50` unique prompt/test digests, `0` forbidden stdlib violations, and `0.0656` max pairwise AST Jaccard similarity.

2. **Hardened Dual-Backend Sandbox (`Dockerfile.sandbox`, `benchmark/sandbox.py`):**
   - **Kernel-Isolated Docker (`--require-docker` / `--docker`):** Non-root `65534:65534` Python 3.12 container with `--network none`, `--read-only` rootfs, `64` PID ceiling, `256m` memory limit, and dropped Linux capabilities.
   - **Local Process-Group Fallback:** Isolated `0700` scratch directory, static AST pre-screen, PEP 578 runtime `sys.addaudithook` syscall blocker, `RLIMIT_CPU`/`RLIMIT_FSIZE`, and `SIGKILL` process-group reaping.

3. **Live Frontier, API & Open-Weights Model Adapters (`benchmark/runner.py`, `benchmark/cli_adapters.py`):**
   - Supports OpenAI / vLLM / SGLang (`openai:<id>`, `vllm:<id>`), Anthropic (`anthropic:<id>`), local Ollama (`ollama:<id>`), subscription CLI workers (`codex-cli:<id>`, `claude-cli:<id>`), and instant deterministic offline calibration profiles (`reference-oracle`, `frontier-v2-checkpoint`, `base-sft-v1`).
   - Interleaved `ThreadPoolExecutor` runner (`--workers 12`) with provider semaphores and Chen et al. unbiased `pass@k` estimation.

4. **Ready-to-Train RLVR / GRPO, DPO & SFT Data Factory (`benchmark/post_training.py`, `sample_run/`):**
   - `rlvr_grpo_rollouts.jsonl` (`150` rollouts, `truemarch.rlvr-grpo.v1`): binary reward, dense partial test-pass reward, and per-task group-normalized GRPO advantage.
   - `dpo_preference_pairs.jsonl` (`51` pairs across `26` tasks, `truemarch.dpo-pair.v1`): verified passing `chosen` vs failing `rejected` completions ranked by reward margin with execution stack traces.
   - `sft_gold_trajectories.jsonl` (`123` trajectories across all `50` tasks, `truemarch.sft-gold.v1`): AST-validated, SHA-256 deduplicated passing chat trajectories.
   - `POST_TRAINING_GUIDE.md`: ready-to-run launchers for **HuggingFace TRL (`GRPOTrainer`, `DPOTrainer`, `SFTTrainer`)**, **OpenRLHF**, and **Verl**.

5. **Interactive Offline HTML5 Executive Cockpit (`benchmark/report.py`, `benchmark/cockpit_v2.py`):**
   - Generates `truemarch_benchmark_report.html` (interactive 3x3 heatmaps, model/category/outcome slicing, generated Python code viewer, and 1-click JSONL export), `score_matrix.csv`, `report.md`, and `summary.json`.

## Quickstart

```bash
# 1. Build the hardened non-root Python 3.12 sandbox image
docker build -f Dockerfile.sandbox -t truemarch-sandbox:py312 .

# 2. List all 50 coding challenges and run the anti-contamination AST audit
python3 -m benchmark.cli list
python3 -m benchmark.cli audit

# 3. Run instant offline calibration across all 50 challenges in Docker
python3 -m benchmark.cli run --docker --workers 8 --out ./out_calibration

# 4. Evaluate live frontier & open-weights models (vLLM, Ollama, OpenAI, Anthropic, or CLI)
python3 -m benchmark.cli run \
  --models "codex-cli:gpt-6.2-sol,claude-cli:claude-opus-5-5,ollama:gemma4:26b" \
  --require-docker --workers 12 --out ./out_live

# 5. Run the deterministic 48-test verification suite
python3 -m unittest discover -s tests -v
```
