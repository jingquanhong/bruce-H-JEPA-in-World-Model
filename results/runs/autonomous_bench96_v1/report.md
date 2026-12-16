# End-to-End Autonomous Route + Micro-Step Paired Benchmark

- Paired conditions: 48 (16 low + 32 high)
- Total runs: 144 | `bypass_time_cost`: 3.5

## Overall Summary

| Method | Successes | Trials | Success Rate | Wilson 95% CI | Route Match | Mean Tilt (deg) |
|---|---|---|---|---|---|---|
| `hierarchy` | 46 | 48 | 95.8% | [86.0%, 98.8%] | 47/48 (97.9%) | 8.57 |
| `flat` | 44 | 48 | 91.7% | [80.4%, 96.7%] | 44/48 (91.7%) | 8.76 |
| `rule` | 44 | 48 | 91.7% | [80.4%, 96.7%] | 48/48 (100.0%) | 9.19 |

## Breakdown by Expected Route

| Method | Group | Successes | Route Match | Mean Time (s) | Failures |
|---|---|---|---|---|---|
| `hierarchy` | Low (expected cross) | 16/16 (100.0%) | 16/16 (100.0%) | 9.06 | {} |
| `hierarchy` | High (expected bypass) | 30/32 (93.8%) | 31/32 (96.9%) | 38.84 | {'support_gate_timeout': 1, 'tilt_over15': 1} |
| `flat` | Low (expected cross) | 16/16 (100.0%) | 16/16 (100.0%) | 9.06 | {} |
| `flat` | High (expected bypass) | 28/32 (87.5%) | 28/32 (87.5%) | 36.49 | {'actuator_guard': 1, 'tilt_over15': 2, 'support_gate_timeout': 1} |
| `rule` | Low (expected cross) | 16/16 (100.0%) | 16/16 (100.0%) | 9.05 | {} |
| `rule` | High (expected bypass) | 28/32 (87.5%) | 32/32 (100.0%) | 40.53 | {'tilt_over15': 4} |

## Paired Statistical Hypothesis Tests

| Scope | Comparison | Discordant (H+/M- vs H-/M+) | McNemar p (2-sided / 1-sided) | `tilt_over15` Avoidance p (2-sided / 1-sided) | Mean Tilt (deg) | Paired-t p (1-sided) |
|---|---|---|---|---|---|---|
| `overall` | `hierarchy_vs_rule` | 4 vs 2 | 0.6875 / 0.3438 | 0.3750 / 0.1875 | 8.57 vs 9.19 | 0.0795 |
| `overall` | `hierarchy_vs_flat` | 3 vs 1 | 0.6250 / 0.3125 | 1.0000 / 0.5000 | 8.57 vs 8.76 | 0.2568 |
| `high_bypass` | `hierarchy_vs_rule` | 4 vs 2 | 0.6875 / 0.3438 | 0.3750 / 0.1875 | 8.03 vs 8.99 | 0.0748 |
| `high_bypass` | `hierarchy_vs_flat` | 3 vs 1 | 0.6250 / 0.3125 | 1.0000 / 0.5000 | 8.03 vs 8.33 | 0.2480 |

## Online Replanning Inference Latency (50 Hz control loop = 20 ms budget)

| Method | Steady Calls | Mean (ms) | Median (ms) | P95 (ms) | Max (ms) | Cold-Start Mean (ms) |
|---|---|---|---|---|---|---|
| `hierarchy` | 296 | 5.00 | 3.79 | 6.51 | 65.77 | 10.6 |
| `flat` | 272 | 3.95 | 3.63 | 5.42 | 25.04 | 9.3 |
