# BRUCE H-JEPA: World-Model Obstacle Negotiation

A research codebase and simulation benchmark for **armless BRUCE humanoid obstacle crossing, lateral bypass, and contact-aware replanning** in MuJoCo using **Hierarchical Joint Embedding Predictive Architectures (H-JEPA)**, action-conditioned future prediction, and whole-body inverse dynamics control (WBC).

---

## Overview

This repository contains the active simulation, control, world-model training, and evaluation code for BRUCE obstacle negotiation, along with the trained predictor weights (`models/`) and key benchmark reports (`code/results_summary/`).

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
├── code/results_summary/    # Key benchmark reports (JSON) and representative demo results
└── run.sh              # Local CLI entry point
```

> **Datasets & Full Artifacts**:
> - **Offline Trajectory & Benchmark Dataset (`data/`, ~77.5 GB)**:
>   - ModelScope (sync in progress): [CodexLovers/Bruce_H-JEPA_in_WorldModel_data](https://modelscope.cn/datasets/CodexLovers/Bruce_H-JEPA_in_WorldModel_data) — includes the original 73 GB (`7,812` files) offline trajectory collections plus the newly added `raw/autonomous_bench96_v1` (3.9 GB, `8,377` files) and `raw/zeroshot_ood_v1` (559 MB, `1,069` files) benchmark rollouts.
>   - Hugging Face (partial upload): [durandalzip/Bruce_H-JEPA_in_WorldModel_data](https://huggingface.co/datasets/durandalzip/Bruce_H-JEPA_in_WorldModel_data)
> - **Full Raw Rollouts (`results/`, 27 GB)**: Stored externally due to GitHub's 100 MB per-file and repository size limits; key benchmark reports and representative videos are included in `code/results_summary/`.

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

# End-to-end autonomous paired benchmark (16 low + 32 high conditions x 3 methods = 144 runs)
./run.sh autonomous-bench --n-low 16 --n-high 32 --out results/runs/autonomous_bench96_v1 --workers 2

# Zero-shot OOD generalization suite (8 OOD scenarios x 8 seeds x 3 methods = 192 runs)
./run.sh zeroshot --suite paired192 --seeds-per-scenario 8 --out results/runs/zeroshot_ood192_v1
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

### End-to-End Autonomous Macro + Micro Paired Benchmark (144 runs, Method B)

Summary from `code/results_summary/autonomous_bench96_v1/report.md` (48 paired conditions: 16 low + all 32 high-obstacle conditions × 3 methods, `bypass_time_cost=3.5`, no hardcoded height threshold for learned methods):

| Method | Successes / Trials | Success Rate | Wilson 95% CI | Autonomous Route Match | Mean Max Tilt |
|---|---|---|---|---|---|
| **`hierarchy` (End-to-End H-JEPA)** | **46 / 48** | **95.8%** | `[86.0%, 98.8%]` | `47 / 48 (97.9%)` | **8.57°** |
| **`flat` (End-to-End Flat-JEPA)** | 44 / 48 | 91.7% | `[80.4%, 96.7%]` | `44 / 48 (91.7%)` | 8.76° |
| **`rule` (Height-Threshold Rule)** | 44 / 48 | 91.7% | `[80.4%, 96.7%]` | `48 / 48 (100.0%)` | 9.19° |

#### Breakdown by Obstacle Height Group

| Method | Group | Successes | Autonomous Route Match | Mean Time (s) | Failures |
|---|---|---|---|---|---|
| **`hierarchy`** | Low (expected `cross`, 16 pairs) | **16 / 16 (100.0%)** | `16 / 16 (100.0%)` | 9.06 | None |
| **`hierarchy`** | High (expected `bypass`, all 32 pairs) | **30 / 32 (93.8%)** | `31 / 32 (96.9%)` | 38.84 | `support_gate_timeout`: 1, `tilt_over15`: 1 |
| **`flat`** | Low (expected `cross`, 16 pairs) | 16 / 16 (100.0%) | `16 / 16 (100.0%)` | 9.06 | None |
| **`flat`** | High (expected `bypass`, all 32 pairs) | 28 / 32 (87.5%) | `28 / 32 (87.5%)` | 36.49 | `actuator_guard`: 1, `tilt_over15`: 2, `support_gate_timeout`: 1 |
| **`rule`** | Low (expected `cross`, 16 pairs) | 16 / 16 (100.0%) | `16 / 16 (100.0%)` | 9.05 | None |
| **`rule`** | High (expected `bypass`, all 32 pairs) | 28 / 32 (87.5%) | `32 / 32 (100.0%)` | 40.53 | `tilt_over15`: 4 |

- **Paired Hypothesis Tests** (`code/results_summary/autonomous_bench96_v1/summary.json`):
  - `hierarchy` vs `rule` (high-obstacle 32 pairs): `4` vs `2` discordant pairs (McNemar 2-sided $p = 0.6875$), `tilt_over15` avoidance `4` vs `1` (1-sided $p = 0.1875$), mean max tilt `8.03°` vs `8.99°` (1-sided paired-$t$ $p = 0.0748$).
  - `hierarchy` vs `flat` (high-obstacle 32 pairs): `3` vs `1` discordant pairs (McNemar 2-sided $p = 0.6250$), mean max tilt `8.03°` vs `8.33°` (1-sided paired-$t$ $p = 0.2480$).
- **Online Replanning Inference Latency** (296 steady-state `hierarchy` calls within the 20 ms / 50 Hz control loop budget): **5.00 ms mean / 3.79 ms median / 6.51 ms P95** (cold-start first call: 10.6 ms).

#### `bypass_time_cost` Sensitivity Ablation (`code/results_summary/autonomous_bench96_v1/ablation_report.md`)

Evaluated across all 32 paired conditions (16 low + 16 high):

| `bypass_time_cost` | H Low (`cross`) | H High (`bypass`) | H Overall | Flat Overall |
|---|---|---|---|---|
| `0.0 – 1.0` | 0/16 (0.0%) | 16/16 (100.0%) | 16/32 (50.0%) | 17/32 (53.1%) |
| `2.0` | 16/16 (100.0%) | 16/16 (100.0%) | **32/32 (100.0%)** | 25/32 (78.1%) |
| `2.5 – 3.0` | 16/16 (100.0%) | 16/16 (100.0%) | **32/32 (100.0%)** | 30/32 (93.8%) |
| `3.5 – 4.0` | 16/16 (100.0%) | 15/16 (93.8%) | **31/32 (96.9%)** | 30/32 (93.8%) |
| `4.5 – 8.0` | 16/16 (100.0%) | 9/16 (56.2%) | 25/32 (78.1%) | 30/32 → 25/32 |

### Zero-Shot OOD Generalization Benchmark (192 runs, Calibrated Method A)

Frozen weights (no retraining) evaluated on 8 unseen OOD scenarios × 8 fresh seeds × 3 methods (`192` paired episodes total; `code/results_summary/zeroshot_ood192_v1/report.md`, `bypass_time_cost=3.5`), covering unseen obstacle geometries (`pyramid`, `stair_pair`, `trapezoid`, `round_tri`, `chamfered`, `roof_offset`), reduced friction (`mu=0.50`), and lateral push (`3.5 N`):

| Method | Overall Success (64 pairs) | Wilson 95% CI | High-Obstacle OOD (32 pairs) | `tilt_over15` Falls | Route Match | Mean Max Tilt |
|---|---|---|---|---|---|---|
| **`hierarchy` (End-to-End H-JEPA)** | **58 / 64 (90.6%)** | `[81.0%, 95.6%]` | **32 / 32 (100.0%)** | **0** | **64 / 64 (100.0%)** | **8.91°** |
| **`flat` (End-to-End Flat-JEPA)** | 57 / 64 (89.1%) | `[79.1%, 94.6%]` | 31 / 32 (96.9%) | 1 | **64 / 64 (100.0%)** | 9.02° |
| **`rule` (Height-Threshold Rule)** | **60 / 64 (93.8%)** | `[85.0%, 97.5%]` | 28 / 32 (87.5%) | 4 | **64 / 64 (100.0%)** | 9.43° |

- **Per-Scenario Highlights**: On 7 of 8 unseen scenarios (`56 / 56` trials), `hierarchy` achieved **100.0%** success (`ood_pyramid_low`, `ood_trapezoid_low_friction`, `ood_round_tri_push_low`, `ood_trapezoid_high`, `ood_chamfered_high`, `ood_roof_offset_high`, `ood_double_low_friction_high`). Across all **32 high-obstacle OOD** trials (`trapezoid`, `chamfered`, `roof_offset`, `double_low_friction`), `hierarchy` achieved **32 / 32 (100.0%)** with **0 falls**, whereas `rule` dropped to **28 / 32 (87.5%)** with **4 `tilt_over15` falls** (`ood_trapezoid_high` `6/8`, `ood_roof_offset_high` `6/8`). The single weakness of both learned world models (`hierarchy` and `flat`) occurred on `ood_stair_pair_low` (`2 / 8` vs `rule` `8 / 8`, 6 `actuator_guard` trips), where unseen multi-step geometry triggered torque limits (`low_cross` McNemar 2-sided $p = 0.0312$).
- **Paired Statistical Tests (`hierarchy` vs `rule`)**: On matched seed pairs, `hierarchy` significantly lowers peak torso tilt compared to `rule` — **overall paired $t$-test $p = 0.0340$** ($p < 0.05$) and **high-obstacle paired $t$-test $p = 0.0360$** ($p < 0.05$). Overall success rate McNemar 2-sided $p = 0.7539$; high-obstacle success rate McNemar 1-sided $p = 0.0625$ (2-sided $p = 0.1250$); `tilt_over15` fall avoidance (0 vs 4) 1-sided $p = 0.0625$. Earlier 30-run calibrated diagnostic results remain archived in `code/results_summary/zeroshot_ood_v2/report.md`.
- **Planner-Cost Revision (`zeroshot_ood192_v1` vs `zeroshot_ood192_v2`)**: The table above reports the initial `v1` benchmark (`code/results_summary/zeroshot_ood192_v1/report.md`). A follow-up evaluation on the exact same 192 paired conditions—same seeds, obstacle geometries, frozen model weights, WBC controller, and unchanged `actuator_guard` thresholds—is archived in `code/results_summary/zeroshot_ood192_v2/report.md`. The sole change between `v1` and `v2` is adding two soft penalties to micro-replanning in `code/simulation/bruce_robust_event_capture_sim.py` (`PhaseAwareRuntime`): a remaining-swing lateral velocity penalty `swing_effort` (`w_eff = 0.35`, `(v_lat / 0.08)^2`) and a predicted peak joint-speed penalty `act_pen` (`0.15`, above `6.5 rad/s`). Without retraining or relaxing physical guards, this eliminates all 6 `actuator_guard` trips on `ood_stair_pair_low`, improving `hierarchy` from `58 / 64 (90.6%)` (`v1`) to `64 / 64 (100.0%)` (`v2`, mean max tilt `8.89°`, overall paired $t$-test $p = 0.0299$) and `flat` from `57 / 64 (89.1%)` to `63 / 64 (98.4%)`, while `rule` remains unchanged at `60 / 64 (93.8%)`. Cite `v1` or `v2` explicitly and do not mix metrics across versions.

#### Zero-Shot Unseen Obstacle Shape Rollout Videos (Frozen H-JEPA)

Representative rollouts of frozen **H-JEPA (`hierarchy`)** encountering **unseen obstacle geometries and physical perturbations** (no retraining or weight fine-tuning). Inline previews are animated GIFs (`2×` speed for `cross`, `5×` speed for `bypass`), with direct links to full-resolution `.mp4` recordings under [`code/results_summary/zeroshot_ood192_v1/videos/`](code/results_summary/zeroshot_ood192_v1/videos/):

**Unseen Low-Obstacle Crossing (`cross`, 2× GIF preview)**

| Pyramid (`ood_pyramid_low`, `s96001`) | Double-Step Stair Pair (`ood_stair_pair_low`, `s96023`) |
|---|---|
| ![Pyramid OOD Crossing](code/results_summary/zeroshot_ood192_v1/videos/ood_pyramid_low_hjepa.gif) | ![Double-Step Stair OOD Crossing](code/results_summary/zeroshot_ood192_v1/videos/ood_stair_pair_low_hjepa.gif) |
| Route: `cross` · `9.1 s` · Max tilt `8.8°` · [Full MP4](code/results_summary/zeroshot_ood192_v1/videos/ood_pyramid_low_hjepa.mp4) | Route: `cross` · `9.1 s` · Max tilt `10.1°` · [Full MP4](code/results_summary/zeroshot_ood192_v1/videos/ood_stair_pair_low_hjepa.mp4) |

| Trapezoid + Low Friction `mu=0.50` (`s96041`) | Rounded Triangle + `3.5 N` Push (`s96061`) |
|---|---|
| ![Trapezoid Low Friction OOD Crossing](code/results_summary/zeroshot_ood192_v1/videos/ood_trapezoid_low_friction_hjepa.gif) | ![Rounded Triangle Lateral Push OOD Crossing](code/results_summary/zeroshot_ood192_v1/videos/ood_round_tri_push_low_hjepa.gif) |
| Route: `cross` · `9.1 s` · Max tilt `8.78°` · [Full MP4](code/results_summary/zeroshot_ood192_v1/videos/ood_trapezoid_low_friction_hjepa.mp4) | Route: `cross` · `9.0 s` · Max tilt `9.97°` · [Full MP4](code/results_summary/zeroshot_ood192_v1/videos/ood_round_tri_push_low_hjepa.mp4) |

**Unseen High-Obstacle Autonomous Bypass (`bypass`, 5× GIF preview)**

| High Trapezoid (`s96085`, `Rule` failed `tilt_over15`) | Chamfered High Obstacle (`s96101`) |
|---|---|
| ![High Trapezoid OOD Bypass](code/results_summary/zeroshot_ood192_v1/videos/ood_trapezoid_high_hjepa.gif) | ![Chamfered High OOD Bypass](code/results_summary/zeroshot_ood192_v1/videos/ood_chamfered_high_hjepa.gif) |
| Route: `bypass` · `48.2 s` · Max tilt `7.82°` · [Full MP4](code/results_summary/zeroshot_ood192_v1/videos/ood_trapezoid_high_hjepa.mp4) | Route: `bypass` · `43.6 s` · Max tilt `8.0°` · [Full MP4](code/results_summary/zeroshot_ood192_v1/videos/ood_chamfered_high_hjepa.mp4) |

| Offset Pitched Roof (`s96123`, `Rule` failed `tilt_over15`) | Double-Step High + Low Friction `mu=0.50` (`s96141`) |
|---|---|
| ![Offset Roof OOD Bypass](code/results_summary/zeroshot_ood192_v1/videos/ood_roof_offset_high_hjepa.gif) | ![Double-Step Low Friction High OOD Bypass](code/results_summary/zeroshot_ood192_v1/videos/ood_double_low_friction_high_hjepa.gif) |
| Route: `bypass` · `44.3 s` · Max tilt `8.13°` · [Full MP4](code/results_summary/zeroshot_ood192_v1/videos/ood_roof_offset_high_hjepa.mp4) | Route: `bypass` · `43.8 s` · Max tilt `8.84°` · [Full MP4](code/results_summary/zeroshot_ood192_v1/videos/ood_double_low_friction_high_hjepa.mp4) |

### Frozen Paired Micro-Control Benchmark (192 runs)

Summary from the 192-run paired evaluation (`code/results_summary/reliability64_report_v1/report.json`):

| Study | Saved Outcome | Notes |
|---|---|---|
| **192 runs / 64 paired conditions** | **H-JEPA 63/64 (98.4%)**, Rule 59/64 (92.2%), Flat 58/64 (90.6%); Crossing 32/32 for all | Comparable performance; paired differences did not reach $p < 0.05$ |
| **Autonomous macro route (24 runs)** | H-JEPA 8/8, Rule 8/8, Flat 7/8 | Separate small study |
| **Contact-event timing (30 runs)** | H variants & Rule 6/6; Flat 4/6 | Fixed/event H trajectories coincide |
| **Event mechanism (56 runs)** | H variants 7/8, Rule 6/8, Flat 8/8 | Prediction improvements do not establish hierarchy control superiority |

### Publication Figures & LaTeX Tables

Ready-to-use 300 DPI figures and `booktabs` LaTeX tables generated by `tools/generate_paper_figures.py` are stored under `code/results_summary/paper_figures/`:
- `fig1_benchmark_comparison.png` — Success rates (Wilson 95% CI) & high-obstacle `tilt_over15` fall counts across all 192-run and 144-run benchmarks.
- `fig2_ablation_and_latency.png` — `bypass_time_cost` sensitivity plateau & 50 Hz online replanning inference latency distribution.
- `fig3_autonomous_keyframes.png` — Bidirectional autonomous route switching keyframes (`cross` 9.06 s vs. `bypass` 43.98 s).
- `fig4_rule_fail_vs_hjepa_success.png` — Paired high-obstacle comparison (`s91408`: `Rule` `tilt_over15` vs. `H-JEPA` success).
- `paper_tables.tex` — Ready-to-paste LaTeX tables for paper manuscripts.

![Benchmark Comparison](code/results_summary/paper_figures/fig1_benchmark_comparison.png)

![Ablation and Inference Latency](code/results_summary/paper_figures/fig2_ablation_and_latency.png)

---

## Acknowledgements & License

Built upon [H-JEPA](https://github.com/kevinghst/H-JEPA) and [BRUCE](https://wiki.bruce-op.com/index.php/Main_Page). Upstream licenses and copyright notices are preserved in `LICENSE` and `BRUCE-OP-main/`.
