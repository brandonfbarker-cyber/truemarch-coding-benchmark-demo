# TrueMarch — AI Coding & SWE Benchmark Executive Report

- **Run ID:** `tm-20261128T073834Z-6c7fff22`
- **Generated At:** `2026-11-28T07:38:44+00:00`
- **Benchmark Version:** `1.0.0`
- **Schema:** `truemarch.benchmark-summary.v1`
- **Total Tasks:** `12` (loaded specs: `12`)
- **Sandbox Backend:** `process-rlimit`
- **Evaluated Trajectories:** `144`

## Multi-Model Leaderboard

| Rank | Model | Tasks | Samples/Task | pass@1 | pass@k | Avg Latency (ms) |
| ---: | :--- | ---: | ---: | ---: | ---: | ---: |
| 1 | `reference-oracle` | 12 | 4 | 100.0% | 100.0% | 58.86 |
| 2 | `frontier-v2-checkpoint` | 12 | 4 | 66.7% | 95.8% | 74.43 |
| 3 | `base-sft-v1` | 12 | 4 | 27.1% | 45.8% | 58.31 |

## Performance by Task Type

| Model | Algorithms | Bug Fixing | Software Engineering |
| :--- | ---: | ---: | ---: |
| `reference-oracle` | 100.0% (16/16) | 100.0% (16/16) | 100.0% (16/16) |
| `frontier-v2-checkpoint` | 68.8% (11/16) | 56.2% (9/16) | 75.0% (12/16) |
| `base-sft-v1` | 12.5% (2/16) | 25.0% (4/16) | 43.8% (7/16) |

## Performance by Difficulty

| Model | Easy | Medium | Hard |
| :--- | ---: | ---: | ---: |
| `reference-oracle` | 100.0% (16/16) | 100.0% (16/16) | 100.0% (16/16) |
| `frontier-v2-checkpoint` | 100.0% (16/16) | 62.5% (10/16) | 37.5% (6/16) |
| `base-sft-v1` | 68.8% (11/16) | 12.5% (2/16) | 0.0% (0/16) |

## 3 × 3 Category × Difficulty Matrix

### `reference-oracle`

| Category \ Difficulty | Easy | Medium | Hard |
| :--- | ---: | ---: | ---: |
| **Algorithms** | 100.0% (4/4) | 100.0% (8/8) | 100.0% (4/4) |
| **Bug Fixing** | 100.0% (4/4) | 100.0% (4/4) | 100.0% (8/8) |
| **Software Engineering** | 100.0% (8/8) | 100.0% (4/4) | 100.0% (4/4) |

### `frontier-v2-checkpoint`

| Category \ Difficulty | Easy | Medium | Hard |
| :--- | ---: | ---: | ---: |
| **Algorithms** | 100.0% (4/4) | 62.5% (5/8) | 50.0% (2/4) |
| **Bug Fixing** | 100.0% (4/4) | 75.0% (3/4) | 25.0% (2/8) |
| **Software Engineering** | 100.0% (8/8) | 50.0% (2/4) | 50.0% (2/4) |

### `base-sft-v1`

| Category \ Difficulty | Easy | Medium | Hard |
| :--- | ---: | ---: | ---: |
| **Algorithms** | 50.0% (2/4) | 0.0% (0/8) | 0.0% (0/4) |
| **Bug Fixing** | 75.0% (3/4) | 25.0% (1/4) | 0.0% (0/8) |
| **Software Engineering** | 75.0% (6/8) | 25.0% (1/4) | 0.0% (0/4) |

## Failure Taxonomy

| Model | `passed` | `assertion_failed` | `syntax_error` | `runtime_error` | `timeout` | `sandbox_violation` |
| :--- | ---: | ---: | ---: | ---: | ---: | ---: |
| `reference-oracle` | 48 | 0 | 0 | 0 | 0 | 0 |
| `frontier-v2-checkpoint` | 32 | 14 | 2 | 0 | 0 | 0 |
| `base-sft-v1` | 13 | 21 | 8 | 6 | 0 | 0 |

## RLVR / SFT Evaluation Dataset Summary

- **Record Schema:** `truemarch.eval-record.v1`
- **Total Trajectories:** `144`
- **Positive Reward (`1.0`):** `93`
- **Zero Reward (`0.0`):** `51`
