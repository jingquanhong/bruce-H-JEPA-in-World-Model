# End-to-End Autonomous Route + Micro-Step Paired Benchmark

- Paired conditions: 32 (16 low + 16 high)
- Total runs: 96 | `bypass_time_cost`: 3.5

## Overall Summary

| Method | Successes | Trials | Success Rate | Wilson 95% CI | Route Match | Mean Tilt (deg) |
|---|---|---|---|---|---|---|
| `hierarchy` | 32 | 32 | 100.0% | [89.3%, 100.0%] | 31/32 (96.9%) | 8.92 |
| `flat` | 30 | 32 | 93.8% | [79.9%, 98.3%] | 30/32 (93.8%) | 9.17 |
| `rule` | 30 | 32 | 93.8% | [79.9%, 98.3%] | 32/32 (100.0%) | 9.32 |

## Breakdown by Expected Route

| Method | Group | Successes | Route Match | Mean Time (s) | Failures |
|---|---|---|---|---|---|
| `hierarchy` | Low (expected cross) | 16/16 (100.0%) | 16/16 (100.0%) | 9.06 | {} |
| `hierarchy` | High (expected bypass) | 16/16 (100.0%) | 15/16 (93.8%) | 38.81 | {} |
| `flat` | Low (expected cross) | 16/16 (100.0%) | 16/16 (100.0%) | 9.06 | {} |
| `flat` | High (expected bypass) | 14/16 (87.5%) | 14/16 (87.5%) | 37.34 | {'actuator_guard': 1, 'tilt_over15': 1} |
| `rule` | Low (expected cross) | 16/16 (100.0%) | 16/16 (100.0%) | 9.05 | {} |
| `rule` | High (expected bypass) | 14/16 (87.5%) | 16/16 (100.0%) | 40.15 | {'tilt_over15': 2} |
