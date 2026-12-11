# Zero-Shot OOD Generalization Benchmark

Frozen weights (no retraining); end-to-end autonomous macro route + micro step selection.

## Summary by Method

| Method | Successes | Trials | Success Rate |
|---|---|---|---|
| `hierarchy` | 1 | 4 | 25.0% |
| `flat` | 1 | 4 | 25.0% |
| `rule` | 3 | 4 | 75.0% |

## Per-Scenario Details

| Scenario | Method | Success | Outcome | Route Selected | Max Tilt (deg) | Collision |
|---|---|---|---|---|---|---|
| `ood_shape_pyramid_low` | `hierarchy` | False | `detour_route_not_satisfied` | `bypass` | 7.87 | False |
| `ood_shape_pyramid_low` | `flat` | False | `detour_route_not_satisfied` | `bypass` | 7.89 | False |
| `ood_shape_pyramid_low` | `rule` | True | `crossing_success` | `cross` | 9.19 | False |
| `ood_shape_skew_high` | `hierarchy` | False | `actuator_guard` | `bypass` | 12.35 | False |
| `ood_shape_skew_high` | `flat` | False | `actuator_guard` | `bypass` | 11.31 | False |
| `ood_shape_skew_high` | `rule` | False | `actuator_guard` | `bypass` | 12.26 | False |
| `ood_low_friction_cross` | `hierarchy` | True | `crossing_success` | `bypass` | 7.74 | False |
| `ood_low_friction_cross` | `flat` | True | `crossing_success` | `bypass` | 7.71 | False |
| `ood_low_friction_cross` | `rule` | True | `crossing_success` | `cross` | 9.49 | False |
| `ood_push_disturbance_cross` | `hierarchy` | False | `tilt_over15` | `bypass` | 17.21 | False |
| `ood_push_disturbance_cross` | `flat` | False | `tilt_over15` | `bypass` | 17.21 | False |
| `ood_push_disturbance_cross` | `rule` | True | `crossing_success` | `cross` | 9.55 | False |
