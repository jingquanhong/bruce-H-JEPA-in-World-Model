# Zero-Shot OOD Generalization Benchmark (paired192, 192 runs)

- Paired OOD conditions: 8 scenarios × 8 fresh seeds = 64 conditions × 3 methods = 192 runs
- Frozen weights (zero retraining); `bypass_time_cost=3.5`

## Overall Summary

| Method | Successes | Trials | Success Rate | Wilson 95% CI | Route Match | `tilt_over15` | Mean Max Tilt (deg) |
|---|---|---|---|---|---|---|---|
| `hierarchy` | 64 | 64 | 100.0% | [94.3%, 100.0%] | 64/64 (100.0%) | 0 | 8.89 |
| `flat` | 63 | 64 | 98.4% | [91.7%, 99.7%] | 64/64 (100.0%) | 1 | 9.01 |
| `rule` | 60 | 64 | 93.8% | [85.0%, 97.5%] | 64/64 (100.0%) | 4 | 9.43 |

## Breakdown by Unseen OOD Scenario

| Scenario | Expected Route | H-JEPA | Flat-JEPA | Rule |
|---|---|---|---|---|
| `ood_pyramid_low` | `cross` | 8/8 (100.0%) | 8/8 (100.0%) | 8/8 (100.0%) |
| `ood_stair_pair_low` | `cross` | 8/8 (100.0%) | 8/8 (100.0%) | 8/8 (100.0%) |
| `ood_trapezoid_low_friction` | `cross` | 8/8 (100.0%) | 8/8 (100.0%) | 8/8 (100.0%) |
| `ood_round_tri_push_low` | `cross` | 8/8 (100.0%) | 8/8 (100.0%) | 8/8 (100.0%) |
| `ood_trapezoid_high` | `bypass` | 8/8 (100.0%) | 8/8 (100.0%) | 6/8 (75.0%) |
| `ood_chamfered_high` | `bypass` | 8/8 (100.0%) | 8/8 (100.0%) | 8/8 (100.0%) |
| `ood_roof_offset_high` | `bypass` | 8/8 (100.0%) | 7/8 (87.5%) | 6/8 (75.0%) |
| `ood_double_low_friction_high` | `bypass` | 8/8 (100.0%) | 8/8 (100.0%) | 8/8 (100.0%) |

## Paired Statistical Hypothesis Tests

| Scope | Comparison | Discordant (H+/M- vs H-/M+) | McNemar p (2-sided / 1-sided) | `tilt_over15` Avoidance p (2-sided / 1-sided) | Mean Tilt (deg) | Paired-t p (1-sided) |
|---|---|---|---|---|---|---|
| `overall` | `hierarchy_vs_rule` | 4 vs 0 | 0.1250 / 0.0625 | 0.1250 / 0.0625 | 8.89 vs 9.43 | 0.0299 |
| `overall` | `hierarchy_vs_flat` | 1 vs 0 | 1.0000 / 0.5000 | 1.0000 / 0.5000 | 8.89 vs 9.01 | 0.1955 |
| `low_cross` | `hierarchy_vs_rule` | 0 vs 0 | 1.0000 / 1.0000 | 1.0000 / 1.0000 | 9.65 vs 9.70 | 0.0000 |
| `low_cross` | `hierarchy_vs_flat` | 0 vs 0 | 1.0000 / 1.0000 | 1.0000 / 1.0000 | 9.65 vs 9.65 | 0.9280 |
| `high_bypass` | `hierarchy_vs_rule` | 4 vs 0 | 0.1250 / 0.0625 | 0.1250 / 0.0625 | 8.13 vs 9.15 | 0.0360 |
| `high_bypass` | `hierarchy_vs_flat` | 1 vs 0 | 1.0000 / 0.5000 | 1.0000 / 0.5000 | 8.13 vs 8.37 | 0.1939 |
