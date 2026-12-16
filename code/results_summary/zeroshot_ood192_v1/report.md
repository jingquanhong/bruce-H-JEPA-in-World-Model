# Zero-Shot OOD Generalization Benchmark (paired192, 192 runs)

- Paired OOD conditions: 8 scenarios × 8 fresh seeds = 64 conditions × 3 methods = 192 runs
- Frozen weights (zero retraining); `bypass_time_cost=3.5`

## Overall Summary

| Method | Successes | Trials | Success Rate | Wilson 95% CI | Route Match | `tilt_over15` | Mean Max Tilt (deg) |
|---|---|---|---|---|---|---|---|
| `hierarchy` | 58 | 64 | 90.6% | [81.0%, 95.6%] | 64/64 (100.0%) | 0 | 8.91 |
| `flat` | 57 | 64 | 89.1% | [79.1%, 94.6%] | 64/64 (100.0%) | 1 | 9.02 |
| `rule` | 60 | 64 | 93.8% | [85.0%, 97.5%] | 64/64 (100.0%) | 4 | 9.43 |

## Breakdown by Unseen OOD Scenario

| Scenario | Expected Route | H-JEPA | Flat-JEPA | Rule |
|---|---|---|---|---|
| `ood_pyramid_low` | `cross` | 8/8 (100.0%) | 8/8 (100.0%) | 8/8 (100.0%) |
| `ood_stair_pair_low` | `cross` | 2/8 (25.0%) | 2/8 (25.0%) | 8/8 (100.0%) |
| `ood_trapezoid_low_friction` | `cross` | 8/8 (100.0%) | 8/8 (100.0%) | 8/8 (100.0%) |
| `ood_round_tri_push_low` | `cross` | 8/8 (100.0%) | 8/8 (100.0%) | 8/8 (100.0%) |
| `ood_trapezoid_high` | `bypass` | 8/8 (100.0%) | 8/8 (100.0%) | 6/8 (75.0%) |
| `ood_chamfered_high` | `bypass` | 8/8 (100.0%) | 8/8 (100.0%) | 8/8 (100.0%) |
| `ood_roof_offset_high` | `bypass` | 8/8 (100.0%) | 7/8 (87.5%) | 6/8 (75.0%) |
| `ood_double_low_friction_high` | `bypass` | 8/8 (100.0%) | 8/8 (100.0%) | 8/8 (100.0%) |

## Paired Statistical Hypothesis Tests

| Scope | Comparison | Discordant (H+/M- vs H-/M+) | McNemar p (2-sided / 1-sided) | `tilt_over15` Avoidance p (2-sided / 1-sided) | Mean Tilt (deg) | Paired-t p (1-sided) |
|---|---|---|---|---|---|---|
| `overall` | `hierarchy_vs_rule` | 4 vs 6 | 0.7539 / 0.8281 | 0.1250 / 0.0625 | 8.91 vs 9.43 | 0.0340 |
| `overall` | `hierarchy_vs_flat` | 1 vs 0 | 1.0000 / 0.5000 | 1.0000 / 0.5000 | 8.91 vs 9.02 | 0.2023 |
| `low_cross` | `hierarchy_vs_rule` | 0 vs 6 | 0.0312 / 1.0000 | 1.0000 / 1.0000 | 9.68 vs 9.70 | 0.2644 |
| `low_cross` | `hierarchy_vs_flat` | 0 vs 0 | 1.0000 / 1.0000 | 1.0000 / 1.0000 | 9.68 vs 9.67 | 0.9610 |
| `high_bypass` | `hierarchy_vs_rule` | 4 vs 0 | 0.1250 / 0.0625 | 0.1250 / 0.0625 | 8.13 vs 9.15 | 0.0360 |
| `high_bypass` | `hierarchy_vs_flat` | 1 vs 0 | 1.0000 / 0.5000 | 1.0000 / 0.5000 | 8.13 vs 8.37 | 0.1939 |
