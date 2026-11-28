# TrueMarch — AI Coding & SWE Benchmark Executive Report

- **Run ID:** `tm-20261128T102212Z-530307f7`
- **Generated At:** `2026-11-28T10:49:03+00:00`
- **Benchmark Version:** `1.0.0`
- **Schema:** `truemarch.benchmark-summary.v1`
- **Total Tasks:** `50` (loaded specs: `50`)
- **Sandbox Backend:** `docker-isolated`
- **Evaluated Trajectories:** `150`

## Multi-Model Leaderboard

| Rank | Model | Tasks | Samples/Task | pass@1 | pass@k | Avg Latency (ms) |
| ---: | :--- | ---: | ---: | ---: | ---: | ---: |
| 1 | `codex-cli:gpt-6.2-sol` | 50 | 1 | 100.0% | 100.0% | 402.43 |
| 2 | `claude-cli:claude-opus-5-5` | 50 | 1 | 98.0% | 98.0% | 410.01 |
| 3 | `ollama:gemma4:26b` | 50 | 1 | 50.0% | 50.0% | 358.14 |

## Performance by Task Type

| Model | Algorithms | Bug Fixing | Software Engineering |
| :--- | ---: | ---: | ---: |
| `codex-cli:gpt-6.2-sol` | 100.0% (18/18) | 100.0% (16/16) | 100.0% (16/16) |
| `claude-cli:claude-opus-5-5` | 94.4% (17/18) | 100.0% (16/16) | 100.0% (16/16) |
| `ollama:gemma4:26b` | 66.7% (12/18) | 56.2% (9/16) | 25.0% (4/16) |

## Performance by Difficulty

| Model | Easy | Medium | Hard |
| :--- | ---: | ---: | ---: |
| `codex-cli:gpt-6.2-sol` | 100.0% (17/17) | 100.0% (17/17) | 100.0% (16/16) |
| `claude-cli:claude-opus-5-5` | 100.0% (17/17) | 94.1% (16/17) | 100.0% (16/16) |
| `ollama:gemma4:26b` | 52.9% (9/17) | 52.9% (9/17) | 43.8% (7/16) |

## 3 × 3 Category × Difficulty Matrix

### `codex-cli:gpt-6.2-sol`

| Category \ Difficulty | Easy | Medium | Hard |
| :--- | ---: | ---: | ---: |
| **Algorithms** | 100.0% (6/6) | 100.0% (6/6) | 100.0% (6/6) |
| **Bug Fixing** | 100.0% (5/5) | 100.0% (6/6) | 100.0% (5/5) |
| **Software Engineering** | 100.0% (6/6) | 100.0% (5/5) | 100.0% (5/5) |

### `claude-cli:claude-opus-5-5`

| Category \ Difficulty | Easy | Medium | Hard |
| :--- | ---: | ---: | ---: |
| **Algorithms** | 100.0% (6/6) | 83.3% (5/6) | 100.0% (6/6) |
| **Bug Fixing** | 100.0% (5/5) | 100.0% (6/6) | 100.0% (5/5) |
| **Software Engineering** | 100.0% (6/6) | 100.0% (5/5) | 100.0% (5/5) |

### `ollama:gemma4:26b`

| Category \ Difficulty | Easy | Medium | Hard |
| :--- | ---: | ---: | ---: |
| **Algorithms** | 50.0% (3/6) | 66.7% (4/6) | 83.3% (5/6) |
| **Bug Fixing** | 80.0% (4/5) | 50.0% (3/6) | 40.0% (2/5) |
| **Software Engineering** | 33.3% (2/6) | 40.0% (2/5) | 0.0% (0/5) |

## Failure Taxonomy

| Model | `passed` | `assertion_failed` | `syntax_error` | `runtime_error` | `timeout` | `sandbox_violation` |
| :--- | ---: | ---: | ---: | ---: | ---: | ---: |
| `codex-cli:gpt-6.2-sol` | 50 | 0 | 0 | 0 | 0 | 0 |
| `claude-cli:claude-opus-5-5` | 49 | 1 | 0 | 0 | 0 | 0 |
| `ollama:gemma4:26b` | 25 | 11 | 5 | 9 | 0 | 0 |

## RLVR / SFT Evaluation Dataset Summary

- **Record Schema:** `truemarch.eval-record.v1`
- **Total Trajectories:** `150`
- **Positive Reward (`1.0`):** `124`
- **Zero Reward (`0.0`):** `26`

<!-- TRUEMARCH_V2_START -->
## Post-Training Exports & Contamination Audit

| Evidence | Count or value | Detail |
| --- | ---: | --- |
| RLVR / GRPO Rollouts | 150 | Rollouts · `truemarch.rlvr-grpo.v1` |
| DPO Preference Pairs | 51 | Pairs · tasks covered 26 · `truemarch.dpo-pair.v1` |
| SFT Gold Trajectories | 123 | AST-deduplicated passes · tasks covered 50 · `truemarch.sft-gold.v1` |
| Tasks with unique SHA-256 prompts and tests | 50 | |
| Max pairwise AST Jaccard | 0.065637 | |
| Forbidden stdlib violations | 0 | |
| Sandbox backend | docker-isolated | |
<!-- TRUEMARCH_V2_END -->
