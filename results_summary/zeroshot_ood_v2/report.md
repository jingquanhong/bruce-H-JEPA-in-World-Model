# Zero-Shot OOD Generalization Benchmark (Calibrated)

Frozen weights (no retraining); end-to-end autonomous macro route + micro step selection (`bypass_time_cost=3.5`).

## Summary by Method

| Method | Successes | Trials | Success Rate | Wilson 95% CI | Route Match | Mean Max Tilt (deg) |
|---|---|---|---|---|---|---|
| `hierarchy` | 9 | 10 | 90.0% | [59.6%, 98.2%] | 10/10 (100.0%) | 9.36 |
| `flat` | 9 | 10 | 90.0% | [59.6%, 98.2%] | 10/10 (100.0%) | 9.33 |
| `rule` | 9 | 10 | 90.0% | [59.6%, 98.2%] | 10/10 (100.0%) | 9.31 |

## Per-Scenario Details

| Scenario | Method | Success | Outcome | Route Selected | Max Tilt (deg) | Collision |
|---|---|---|---|---|---|---|
| `ood_shape_pyramid_low` | `hierarchy` | True | `crossing_success` | `cross` | 9.24 | False |
| `ood_shape_pyramid_low` | `flat` | True | `crossing_success` | `cross` | 9.24 | False |
| `ood_shape_pyramid_low` | `rule` | True | `crossing_success` | `cross` | 9.19 | False |
| `ood_shape_trapezoid_low` | `hierarchy` | True | `crossing_success` | `cross` | 9.45 | False |
| `ood_shape_trapezoid_low` | `flat` | True | `crossing_success` | `cross` | 9.45 | False |
| `ood_shape_trapezoid_low` | `rule` | True | `crossing_success` | `cross` | 9.41 | False |
| `ood_shape_stair_pair_low` | `hierarchy` | True | `crossing_success` | `cross` | 9.89 | False |
| `ood_shape_stair_pair_low` | `flat` | True | `crossing_success` | `cross` | 9.89 | False |
| `ood_shape_stair_pair_low` | `rule` | True | `crossing_success` | `cross` | 9.85 | False |
| `ood_shape_staggered_low` | `hierarchy` | True | `crossing_success` | `cross` | 9.99 | False |
| `ood_shape_staggered_low` | `flat` | True | `crossing_success` | `cross` | 9.99 | False |
| `ood_shape_staggered_low` | `rule` | True | `crossing_success` | `cross` | 9.94 | False |
| `ood_shape_round_triangle_low` | `hierarchy` | True | `crossing_success` | `cross` | 9.25 | False |
| `ood_shape_round_triangle_low` | `flat` | True | `crossing_success` | `cross` | 9.25 | False |
| `ood_shape_round_triangle_low` | `rule` | True | `crossing_success` | `cross` | 9.21 | False |
| `ood_shape_trapezoid_high` | `hierarchy` | True | `crossing_success` | `bypass` | 8.74 | False |
| `ood_shape_trapezoid_high` | `flat` | True | `crossing_success` | `bypass` | 8.56 | False |
| `ood_shape_trapezoid_high` | `rule` | True | `crossing_success` | `bypass` | 8.54 | False |
| `ood_shape_chamfered_high` | `hierarchy` | True | `crossing_success` | `bypass` | 9.02 | False |
| `ood_shape_chamfered_high` | `flat` | True | `crossing_success` | `bypass` | 9.11 | False |
| `ood_shape_chamfered_high` | `rule` | True | `crossing_success` | `bypass` | 9.08 | False |
| `ood_low_friction_cross` | `hierarchy` | True | `crossing_success` | `cross` | 9.53 | False |
| `ood_low_friction_cross` | `flat` | True | `crossing_success` | `cross` | 9.53 | False |
| `ood_low_friction_cross` | `rule` | True | `crossing_success` | `cross` | 9.49 | False |
| `ood_mass_heavy_bypass` | `hierarchy` | False | `actuator_guard` | `bypass` | 8.93 | False |
| `ood_mass_heavy_bypass` | `flat` | False | `actuator_guard` | `bypass` | 8.72 | False |
| `ood_mass_heavy_bypass` | `rule` | False | `actuator_guard` | `bypass` | 8.88 | False |
| `ood_push_disturbance_cross` | `hierarchy` | True | `crossing_success` | `cross` | 9.59 | False |
| `ood_push_disturbance_cross` | `flat` | True | `crossing_success` | `cross` | 9.59 | False |
| `ood_push_disturbance_cross` | `rule` | True | `crossing_success` | `cross` | 9.55 | False |
