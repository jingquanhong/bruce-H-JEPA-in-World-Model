# Zero-Shot OOD Generalization Benchmark (paired192, 24 runs)

- Paired OOD conditions: 1 scenarios × 8 fresh seeds = 8 conditions × 3 methods = 24 runs
- Frozen weights (zero retraining); `bypass_time_cost=3.5`

## Overall Summary

| Method | Successes | Trials | Success Rate | Wilson 95% CI | Route Match | `tilt_over15` | Mean Max Tilt (deg) |
|---|---|---|---|---|---|---|---|
| `hierarchy` | 8 | 8 | 100.0% | [67.6%, 100.0%] | 8/8 (100.0%) | 0 | 9.89 |
| `flat` | 8 | 8 | 100.0% | [67.6%, 100.0%] | 8/8 (100.0%) | 0 | 9.89 |
| `rule` | 8 | 8 | 100.0% | [67.6%, 100.0%] | 8/8 (100.0%) | 0 | 9.94 |

## Breakdown by Unseen OOD Scenario

| Scenario | Expected Route | H-JEPA | Flat-JEPA | Rule |
|---|---|---|---|---|
| `ood_stair_pair_low` | `cross` | 8/8 (100.0%) | 8/8 (100.0%) | 8/8 (100.0%) |

## Paired Statistical Hypothesis Tests

| Scope | Comparison | Discordant (H+/M- vs H-/M+) | McNemar p (2-sided / 1-sided) | `tilt_over15` Avoidance p (2-sided / 1-sided) | Mean Tilt (deg) | Paired-t p (1-sided) |
|---|---|---|---|---|---|---|
| `overall` | `hierarchy_vs_rule` | 0 vs 0 | 1.0000 / 1.0000 | 1.0000 / 1.0000 | 9.89 vs 9.94 | 0.0000 |
| `overall` | `hierarchy_vs_flat` | 0 vs 0 | 1.0000 / 1.0000 | 1.0000 / 1.0000 | 9.89 vs 9.89 | 1.0000 |
| `low_cross` | `hierarchy_vs_rule` | 0 vs 0 | 1.0000 / 1.0000 | 1.0000 / 1.0000 | 9.89 vs 9.94 | 0.0000 |
| `low_cross` | `hierarchy_vs_flat` | 0 vs 0 | 1.0000 / 1.0000 | 1.0000 / 1.0000 | 9.89 vs 9.89 | 1.0000 |
| `high_bypass` | `hierarchy_vs_rule` | 0 vs 0 | 1.0000 / 1.0000 | 1.0000 / 1.0000 | N/A vs N/A | 1.0000 |
| `high_bypass` | `hierarchy_vs_flat` | 0 vs 0 | 1.0000 / 1.0000 | 1.0000 / 1.0000 | N/A vs N/A | 1.0000 |
