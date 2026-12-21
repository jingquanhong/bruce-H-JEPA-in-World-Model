# Thesis Assignment Reinforcement Suite (`thesis_reinforcement_v1`)

Covers Tasks 3.2 (Real-vs-Sim Calibration), 3.4 (Planning Optimization Before vs. After), and 3.6 (Component Ablation & Corridor-Width Test).

## Part A — Planning Optimization Latency & Numerical Equivalence

| Level / Arch | Candidates ($K$) | Unoptimized (ms) | Context Reuse (ms) | Full Optimized (ms) | Speedup | 50 Hz Budget | Max Score Diff | Argmin Match |
|---|---:|---:|---:|---:|---:|---:|---:|---|
| `micro/hierarchy` | 2 | 5.47 | 4.51 | **2.99** (P95 3.55) | **1.83×** | 15.0% | `6.45e-07` | Yes |
| `micro/hierarchy` | 3 | 8.46 | 6.13 | **2.96** (P95 3.30) | **2.86×** | 14.8% | `7.73e-07` | Yes |
| `micro/hierarchy` | 6 | 15.97 | 11.12 | **3.01** (P95 3.42) | **5.30×** | 15.1% | `1.63e-07` | Yes |
| `micro/hierarchy` | 12 | 31.94 | 20.80 | **2.97** (P95 3.47) | **10.75×** | 14.9% | `1.35e-07` | Yes |
| `micro/flat` | 2 | 5.14 | 4.36 | **2.81** (P95 3.19) | **1.83×** | 14.0% | `3.09e-07` | Yes |
| `micro/flat` | 3 | 7.62 | 6.01 | **2.77** (P95 3.21) | **2.75×** | 13.9% | `3.86e-07` | Yes |
| `micro/flat` | 6 | 15.03 | 11.24 | **2.95** (P95 3.55) | **5.10×** | 14.7% | `2.27e-07` | Yes |
| `micro/flat` | 12 | 30.77 | 21.34 | **2.94** (P95 3.43) | **10.46×** | 14.7% | `1.57e-07` | Yes |
| `macro/hierarchy` | 2 | 7.43 | 4.61 | **3.91** (P95 4.39) | **1.90×** | 19.6% | `0.00e+00` | Yes |
| `macro/hierarchy` | 4 | 14.55 | 7.73 | **3.84** (P95 4.20) | **3.79×** | 19.2% | `2.05e-11` | Yes |
| `macro/hierarchy` | 8 | 29.23 | 14.15 | **3.97** (P95 4.35) | **7.36×** | 19.9% | `1.97e-09` | Yes |
| `macro/flat` | 2 | 7.29 | 4.20 | **3.49** (P95 3.71) | **2.09×** | 17.4% | `0.00e+00` | Yes |
| `macro/flat` | 4 | 13.14 | 7.80 | **3.67** (P95 4.12) | **3.58×** | 18.3% | `1.20e-08` | Yes |
| `macro/flat` | 8 | 26.55 | 13.68 | **3.70** (P95 4.36) | **7.17×** | 18.5% | `6.12e-09` | Yes |

## Part B — Real-vs-Sim Basic Motion Calibration

- Archived real BRUCE sessions: **10** | State records: **13,623** | All-10-valid motor records: **467,794** (`invalid=0`)
- Voltage: min `15.30 V`, median `16.15 V`, max `16.34 V`
- Current-loop ID (`output/bruce_repair_20261129/hardware/step-20261129-022239`): uncalibrated `10 ms` transfer RMSE `0.2135 N·m` → calibrated `2 ms lag / 0.25 ms τ` `0.0484 N·m` (**4.41×** reduction)
- `hardware_deployment_qualified = False` (standing + double-support transfer only; single-support inertia and foot-switch compliance uncalibrated).

## Part C1 — Closed-Loop Component Ablation (8 Paired OOD Conditions)

| Variant | Overall | Low (`cross`) | High (`bypass`) | Route Match | Mean Tilt (°) | Mean Peak Speed (rad/s) | Failures |
|---|---:|---:|---:|---:|---:|---:|---|
| Full H-JEPA (v2) | **8/8** | 4/4 | 4/4 | 8/8 | 8.68 | 8.68 | `{}` |
| w/o Ensemble Uncertainty | **8/8** | 4/4 | 4/4 | 8/8 | 8.68 | 8.68 | `{}` |
| w/o Prefix Risk Envelope | **8/8** | 4/4 | 4/4 | 4/8 | 9.84 | 9.39 | `{}` |
| w/o Micro Swing/Speed Penalty (v1) | **7/8** | 3/4 | 4/4 | 8/8 | 8.68 | 8.93 | `{'actuator_guard': 1}` |
| w/o Hierarchy (Flat-JEPA v2) | **7/8** | 4/4 | 3/4 | 8/8 | 9.73 | 8.64 | `{'tilt_over15': 1}` |
| Rule Baseline | **5/8** | 4/4 | 1/4 | 8/8 | 12.09 | 8.82 | `{'tilt_over15': 3}` |

## Part C2 — Obstacle-Width × Corridor-Width Study (Seed `97001`)

| Cell | Height / Width / Half-Corridor (Clearance) | Method | Success | Route | Outcome | Tilt (°) | Speed (rad/s) | Time (s) |
|---|---|---|---:|---|---|---:|---:|---:|
| `narrow_obs_wide_corridor` | 0.06 / 0.30 / 0.65 (0.50 m) | `hierarchy` | PASS | `bypass` | `crossing_success` | 8.10 | 8.88 | 36.32 |
| `narrow_obs_wide_corridor` | 0.06 / 0.30 / 0.65 (0.50 m) | `flat` | FAIL | `bypass` | `tilt_over15` | 16.32 | 9.16 | 33.78 |
| `narrow_obs_wide_corridor` | 0.06 / 0.30 / 0.65 (0.50 m) | `rule` | PASS | `bypass` | `crossing_success` | 7.89 | 9.29 | 37.12 |
| `wide_obs_wide_corridor` | 0.06 / 0.60 / 0.75 (0.45 m) | `hierarchy` | PASS | `bypass` | `crossing_success` | 8.03 | 8.85 | 51.34 |
| `wide_obs_wide_corridor` | 0.06 / 0.60 / 0.75 (0.45 m) | `flat` | PASS | `bypass` | `crossing_success` | 7.95 | 9.19 | 51.42 |
| `wide_obs_wide_corridor` | 0.06 / 0.60 / 0.75 (0.45 m) | `rule` | FAIL | `bypass` | `tilt_over15` | 17.10 | 9.26 | 49.24 |
| `tight_corridor_low_obs` | 0.04 / 0.50 / 0.42 (0.17 m) | `hierarchy` | PASS | `cross` | `crossing_success` | 9.75 | 9.31 | 9.04 |
| `tight_corridor_low_obs` | 0.04 / 0.50 / 0.42 (0.17 m) | `flat` | PASS | `cross` | `crossing_success` | 9.75 | 9.31 | 9.04 |
| `tight_corridor_low_obs` | 0.04 / 0.50 / 0.42 (0.17 m) | `rule` | PASS | `cross` | `crossing_success` | 9.80 | 9.58 | 9.04 |
| `tight_corridor_high_obs` | 0.06 / 0.50 / 0.42 (0.17 m) | `hierarchy` | FAIL | `bypass` | `physical_termination` | 1.33 | 2.78 | 30.26 |
| `tight_corridor_high_obs` | 0.06 / 0.50 / 0.42 (0.17 m) | `flat` | FAIL | `bypass` | `physical_termination` | 1.33 | 2.78 | 30.26 |
| `tight_corridor_high_obs` | 0.06 / 0.50 / 0.42 (0.17 m) | `rule` | FAIL | `bypass` | `physical_termination` | 1.24 | 2.78 | 30.28 |
