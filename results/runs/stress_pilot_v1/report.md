# Multi-Step Bypass Stress-Test Paired Benchmark

- Conditions: 6 (4 elevated noise/low friction + 2 mid-detour push) × 3 methods = 18 runs
- `bypass_time_cost`: 3.5 | Group A: `sensor_noise=0.50, motor_noise=0.50, friction=0.65` | Group B: `±2.5N` lateral push (`0.15s` at `t=10.0s`)

## Overall Summary

| Method | Successes | Trials | Success Rate | Wilson 95% CI | `tilt_over15` | Mean Max Tilt (deg) | Failures |
|---|---|---|---|---|---|---|---|
| `hierarchy` | 2 | 6 | 33.3% | [9.7%, 70.0%] | 4 | 14.02 | {'tilt_over15': 4} |
| `flat` | 2 | 6 | 33.3% | [9.7%, 70.0%] | 4 | 13.98 | {'tilt_over15': 4} |
| `rule` | 2 | 6 | 33.3% | [9.7%, 70.0%] | 4 | 13.49 | {'tilt_over15': 4} |

## Breakdown by Stress Group

| Method | Group | Successes | `tilt_over15` | Mean Max Tilt (deg) | Failures |
|---|---|---|---|---|---|
| `hierarchy` | `noise_friction` | 0/4 (0.0%) | 4 | 16.90 | {'tilt_over15': 4} |
| `hierarchy` | `mid_detour_push` | 2/2 (100.0%) | 0 | 8.26 | {} |
| `flat` | `noise_friction` | 0/4 (0.0%) | 4 | 16.84 | {'tilt_over15': 4} |
| `flat` | `mid_detour_push` | 2/2 (100.0%) | 0 | 8.26 | {} |
| `rule` | `noise_friction` | 0/4 (0.0%) | 4 | 16.13 | {'tilt_over15': 4} |
| `rule` | `mid_detour_push` | 2/2 (100.0%) | 0 | 8.20 | {} |

## Paired Statistical Hypothesis Tests

| Comparison | Discordant (H+/M- vs H-/M+) | McNemar p (2-sided / 1-sided) | `tilt_over15` Avoidance McNemar p (2-sided / 1-sided) | Mean Tilt (deg) | Paired-t p / Wilcoxon p (1-sided) |
|---|---|---|---|---|---|
| `hierarchy_vs_rule` | 0 vs 0 | 1.0000 / 1.0000 | 1.0000 / 1.0000 | 14.02 vs 13.49 | 0.8316 / 0.9062 |
| `hierarchy_vs_flat` | 0 vs 0 | 1.0000 / 1.0000 | 1.0000 / 1.0000 | 14.02 vs 13.98 | 0.5247 / 0.6875 |
