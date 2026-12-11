# BRUCE H-JEPA: World-Model Obstacle Negotiation

A research codebase and simulation benchmark for **armless BRUCE humanoid obstacle crossing, lateral bypass, and contact-aware replanning** in MuJoCo using **Hierarchical Joint Embedding Predictive Architectures (H-JEPA)**, action-conditioned future prediction, and whole-body inverse dynamics control (WBC).

---

## Overview

This repository contains the active simulation, control, world-model training, and evaluation code for BRUCE obstacle negotiation, along with the trained predictor weights (`models/`) and key benchmark reports (`results_summary/`).

1. **Physics & Sensing (`control/`, `simulation/`)**: Robot and obstacle geometry are integrated in MuJoCo (`0.0005 s` physics step, `50 Hz` control step). Observations include `64×64` RGB/depth, joint encoders, IMU, and contact switches. Simulator truth is strictly separated from planner inputs and used only for post-hoc physical auditing.
2. **Hierarchical World Model (`h_jepa/`, `simulation/bruce_step_worldmodel.py`)**:
   - **Frozen 3-level H-JEPA visual-proprioceptive encoder** (`l3_seed42`, vs. 1-level `l1_seed42` for the `flat` baseline) encoding a 9-frame causal history.
   - **Two-timescale action-conditioned prediction heads**:
     - **Level 2 (Fine / Swing-Phase)**: `0.04 s` stride × 24 steps (`0.04 s – 0.96 s`), monitoring posture stability during swing.
     - **Level 3 (Coarse / Cycle-End)**: `0.16 s` stride × 20 steps (`0.16 s – 3.20 s`), predicting end-of-cycle foot placement, COM velocity, upright cosine, and dual-foot support.
3. **Planning & Replanning (`simulation/bruce_step_worldmodel_sim.py`)**: A shared observed-height rule selects the macro route (`cross` vs. `bypass`). At permitted support events, an ensemble of 3 predictor seeds (`42, 43, 44`) rolls out candidate micro-action parameters and scores them by predicted physical cost plus ensemble dispersion (`mean + std`).
4. **Whole-Body Control (`control/`)**: Selected foot/COM targets are tracked by state estimation, preview/capture reference generation, and a bounded OSQP-based whole-body inverse dynamics controller. No external base-support forces are used.
5. **Qualification**: Audits verify complete sole clearance beyond the obstacle far face, zero obstacle collision, zero root support force, actuator-envelope compliance, and a 3-second terminal balance hold.

---

## Repository Layout

```text
.
├── h_jepa/             # H-JEPA encoders, hierarchical models, losses, and configs
├── stable_worldmodel/  # World-model interfaces, data contracts, and solver support
├── simulation/         # Training, evaluation, and MuJoCo experiment pipelines
├── control/            # State estimation, WBC, MuJoCo adapter, actuator & sensor models
├── BRUCE-OP-main/      # Upstream BRUCE robot URDF/math assets (licenses retained)
├── resources/          # Native solver arrays (gpu_runtime excluded from Git)
├── tools/              # Launcher (simulation_project.py), path relocation, verification
├── tests/              # Offline unit tests
├── docs/               # Research notes and historical documentation
├── models/             # Trained H-JEPA / Flat-JEPA checkpoints and model summaries
├── results_summary/    # Key benchmark reports (JSON) and representative demo results
└── run.sh              # Local CLI entry point
```

> **Datasets & Full Artifacts**:
> - **Offline Trajectory Dataset (`data/`, 73 GB, 7,812 files)**:
>   - ModelScope (sync in progress): [CodexLovers/Bruce_H-JEPA_in_WorldModel_data](https://modelscope.cn/datasets/CodexLovers/Bruce_H-JEPA_in_WorldModel_data)
>   - Hugging Face (partial upload): [durandalzip/Bruce_H-JEPA_in_WorldModel_data](https://huggingface.co/datasets/durandalzip/Bruce_H-JEPA_in_WorldModel_data)
> - **Full Raw Rollouts (`results/`, 27 GB)**: Stored externally due to GitHub's 100 MB per-file and repository size limits; key benchmark reports and representative videos are included in `results_summary/`.

---

## Quick Start

### 1. Environment Check

```bash
chmod +x run.sh
./run.sh doctor
```

Dependencies include `torch`, `mujoco`, `numpy`, `h5py`, `scipy`, `osqp`, `cv2`, and `matplotlib` (set `BRUCE_PYTHON=/path/to/python` to override the default interpreter).

### 2. Run Simulation Demos

```bash
# Crossing obstacle (H-JEPA vs. Flat-JEPA vs. Rule baseline)
./run.sh demo --route cross --method hierarchy --out results/runs/cross_h_01
./run.sh demo --route cross --method flat      --out results/runs/cross_flat_01
./run.sh demo --route cross --method rule      --out results/runs/cross_rule_01

# Lateral bypass around obstacle
./run.sh demo --route bypass --method hierarchy --out results/runs/bypass_h_01

# End-to-end autonomous macro route + micro step selection (no height threshold)
./run.sh autonomous --scenario low  --method hierarchy --out results/runs/auto_low_h
./run.sh autonomous --scenario high --method hierarchy --out results/runs/auto_high_h

# 96-run paired autonomous benchmark (32 conditions x 3 methods)
./run.sh autonomous-bench --out results/runs/autonomous_bench96_v1 --workers 2

# Zero-shot OOD generalization suite (unseen shapes, low friction, lateral push)
./run.sh zeroshot --out results/runs/zeroshot_01
```

Each run saves `execution.mp4`, `result.json`, `step_decisions.jsonl`, and `trace.npz`.

#### Live 3D Interactive MuJoCo Viewer

To watch the robot interactively in 3D while the simulation runs (requires a graphical display):

```bash
BRUCE_LIVE_VIEW=1 ./run.sh demo --route cross --method hierarchy --out results/runs/live_cross_01
```

### 3. Retrain Action-Conditioned Predictors

```bash
./run.sh train --updates 600 --out results/runs/common_models_01
./run.sh demo --route cross --models models/runs/common_models_01 --out results/runs/retrained_cross_01
```

Trains 12 arms (`hierarchy`/`flat` × `mixed`/`sim_only` × readout seeds `42/43/44`) from the frozen visual parent (`seed 42`).

### 4. Offline Unit Tests

```bash
PYTHONPATH=simulation:control:tools python -m unittest discover -s tests -p "test_bruce_contact_event_encoding.py"
PYTHONPATH=simulation:control:tools python -m unittest discover -s tests -p "test_physical_hierarchy.py"
```

---

## Key Benchmark Results

### End-to-End Autonomous Macro + Micro Paired Benchmark (96 runs, Method B)

Summary from `results_summary/autonomous_bench96_v1/report.md` (32 paired conditions: 16 low + 16 high × 3 methods, `bypass_time_cost=3.5`, no hardcoded height threshold for learned methods):

| Method | Successes / Trials | Success Rate | Wilson 95% CI | Autonomous Route Match | Mean Max Tilt |
|---|---|---|---|---|---|
| **`hierarchy` (End-to-End H-JEPA)** | **32 / 32** | **100.0%** | `[89.3%, 100.0%]` | `31 / 32 (96.9%)` | **8.92°** |
| **`flat` (End-to-End Flat-JEPA)** | 30 / 32 | 93.8% | `[79.9%, 98.3%]` | `30 / 32 (93.8%)` | 9.17° |
| **`rule` (Height-Threshold Rule)** | 30 / 32 | 93.8% | `[79.9%, 98.3%]` | `32 / 32 (100.0%)` | 9.32° |

Zero-shot OOD diagnostic runs (`ood_shape_pyramid_low`, `ood_shape_skew_high`, `ood_low_friction_cross`, `ood_push_disturbance_cross`) are recorded in `results_summary/zeroshot_ood_v1/report.md`.

### Frozen Paired Micro-Control Benchmark (192 runs)

Summary from the 192-run paired evaluation (`results_summary/reliability64_report_v1/report.json`):

| Study | Saved Outcome | Notes |
|---|---|---|
| **192 runs / 64 paired conditions** | **H-JEPA 63/64 (98.4%)**, Rule 59/64 (92.2%), Flat 58/64 (90.6%); Crossing 32/32 for all | Comparable performance; paired differences did not reach $p < 0.05$ |
| **Autonomous macro route (24 runs)** | H-JEPA 8/8, Rule 8/8, Flat 7/8 | Separate small study |
| **Contact-event timing (30 runs)** | H variants & Rule 6/6; Flat 4/6 | Fixed/event H trajectories coincide |
| **Event mechanism (56 runs)** | H variants 7/8, Rule 6/8, Flat 8/8 | Prediction improvements do not establish hierarchy control superiority |

---

## Acknowledgements & License

Built upon [H-JEPA](https://github.com/kevinghst/H-JEPA) and [BRUCE](https://wiki.bruce-op.com/index.php/Main_Page). Upstream licenses and copyright notices are preserved in `LICENSE` and `BRUCE-OP-main/`.
