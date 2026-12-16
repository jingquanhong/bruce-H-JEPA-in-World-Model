# BRUCE H-JEPA: Obstacle Negotiation

A thesis research workspace for armless BRUCE obstacle crossing, lateral bypass and contact-aware replanning. The active simulation uses MuJoCo, frozen H-JEPA representations, action-conditioned future prediction and feedback whole-body control.

The [code guide and benchmark reports](code/README.md) include demos, training commands and evaluation results. Download the offline datasets from [ModelScope](https://modelscope.cn/datasets/CodexLovers/Bruce_H-JEPA_in_WorldModel_data) or the [partial Hugging Face mirror](https://huggingface.co/datasets/durandalzip/Bruce_H-JEPA_in_WorldModel_data). Place the downloaded collections under `data/` using their original paths.

## Repository layout

```text
H-JEPA/
  code/       # source, controller, robot assets, dependency libraries and tests
  models/     # learned weights and links to their immutable model cards
  data/       # project-generated observations, datasets and training caches
  results/    # simulation executions, protocols, figures, videos and reports
  logs/       # training/execution logs, provenance and cleanup manifests
  real_deploy/ # real-robot deployment scripts and plans
  archives/   # historical source bundles kept for audit and reproduction
  run.sh      # local simulation/training entry
```

The only workspace address is `/home/user/桌面/H-JEPA`. Redundant project aliases and the old `scripts`/`output` directory aliases have been removed. Archived path strings are translated at the JSON read boundary without modifying frozen records. Per-file links in historical results point to the canonical model/data/log storage locations; they do not duplicate the project.

Only project-generated BRUCE datasets are retained. Downloaded upstream Ant evaluation examples were removed. Jump-onto-platform/step-up demonstrations and orange recognition/following experiments were excluded and deleted. These excluded tasks are not part of the thesis comparison.

## Quick start on this workstation

```bash
cd /home/user/桌面/H-JEPA
./run.sh doctor
./run.sh demo --route cross
./run.sh demo --route bypass
```

The launcher uses `/home/user/miniconda3/envs/nudt/bin/python` by default. Override with `BRUCE_PYTHON=/path/to/python`. Dependencies are already installed in that environment. The upstream `pyproject.toml` describes a different environment; do not reinstall it over the working environment as a cleanup step.

Each demo writes a fresh directory under `results/runs/`. Open its `execution.mp4`; inspect `result.json` and `trace.npz` for the outcome and physical audit. Terminal output goes to `logs/terminal/`, event logs to `logs/experiments/`. Existing output directories are never overwritten.

Explicit reproducible runs:

```bash
./run.sh demo --route cross --method hierarchy --out results/runs/cross_h_01
./run.sh demo --route cross --method flat --out results/runs/cross_flat_01
./run.sh demo --route cross --method rule --out results/runs/cross_rule_01
./run.sh demo --route bypass --method hierarchy --out results/runs/bypass_h_01
xdg-open results/runs/bypass_h_01/execution.mp4
```

For each route, the three methods use the same saved geometry and noise seed. This is a replay, not a new independent sample. `--dry-run` prints commands without running or writing files. `./run.sh status` displays the saved study status; it does not resume interrupted jobs.

## Train the predictors

```bash
./run.sh train --updates 600 --out results/runs/common_models_01
./run.sh demo --route cross --models models/runs/common_models_01 --out results/runs/retrained_cross_01
./run.sh demo --route bypass --models models/runs/common_models_01 --out results/runs/retrained_bypass_01
```

The training entry reads nine retained development collections from the archived protocol. It trains H/Flat × mixed auxiliary/simulation-only × readout seeds 42/43/44, for 12 arms. Check `summary.json` for `all_arms_complete` and `frozen_input_integrity`. After completion, weights are physically stored under `models/runs/common_models_01/`, caches under `data/training/runs/common_models_01/`, and protocol/report files remain under `results/runs/common_models_01/`. Compatibility links preserve the training script's expected paths.

Frozen visual parent seed is 42 for all readouts: these are not three independently trained visual backbones. Existing real motor/IMU/contact recordings enter only as previously collected offline auxiliary data. No real camera or real obstacle-crossing labels are invented. No PPO training or robot connection is launched by this entry.

## Implementation

1. **Physics and sensing:** the robot and obstacle geometry are integrated in MuJoCo. Scene parameters define mass, friction, motor response, command delay and sensor perturbations. Observations include image/depth, joints, IMU and contact switches. Simulator truth is separated from planner inputs and used for audit.
2. **Candidates:** bounded crossing, lateral stepping and capture options are proposed. The main 192-run comparison shares an observed-height route rule; JEPA selects micro-action parameters. Learned macro route selection is a separate experiment.
3. **Self-supervised prediction:** H-JEPA representations and action-conditioned heads predict future latent/observable states from recorded continuations. Future targets stop at unknown subsequent decisions; success labels are not training targets. Separate event-adaptation experiments modify representation/readout components and must not be conflated with the frozen-parent baseline.
4. **Planning:** common costs compare predicted foot placement, balance and motion, and trigger replanning at allowed support events. Contact-event timing, shared encoding and path costs have separate mechanism studies.
5. **Execution:** state estimation, foot/COM references and whole-body inverse dynamics produce bounded motor commands. No base-support force is added to manufacture a successful demonstration.
6. **Qualification:** complete soles beyond the far face, no collision, no root support, actuator-envelope compliance and a three-second terminal hold are audited. Bypass additionally requires a verified horizontal route around the obstacle. Failures, software errors and interruptions remain distinct.

This is a compact BRUCE adaptation using actual H-JEPA models. It is not an unchanged reproduction of the full paper planner or WARP-JEPA. Simulation qualification does not establish successful real-robot deployment.

## Thesis evidence and limits

The main evidence is [the paired report](results/experiments/bruce_hjepa_finish_20261206/reliability64_report_v1/report.json).

| Study | Saved outcome | Interpretation |
|---|---|---|
| 192 runs / 64 paired conditions | H 63/64, rule 59/64, Flat 58/64; crossing 32/32 for each | Similar performance; paired differences did not reach p < .05 |
| Autonomous macro route / 24 runs | H 8/8, rule 8/8, Flat 7/8 | Separate small study |
| Contact-event / 30 runs | H variants and rule 6/6; Flat 4/6 | Fixed/event H trajectories coincide; no additional control gain established |
| Event mechanism / 56 runs | H variants 7/8, rule 6/8, Flat 8/8 | Some prediction improvements do not prove hierarchy control superiority |
| Earlier encoder repair / 144 runs | 26 successes, 118 failures | Failed qualification; negative evidence retained |
| Path-score follow-up | Development H 7/8; test interrupted at 105/192 | Incomplete, not merged with completed results |

Current model weights, source experiments, success/failure traces, images, curves and videos are retained. Original report/checkpoint bytes are not rewritten to reflect the new directory layout. Historical source hashes describe historical source: after path refactoring, start a new protocol rather than silently resuming an old frozen batch.

## Provenance and cleanup

See [the current path verification](logs/path_canonicalization_20261210/completion.json) and the [storage migration manifest](logs/research_layout_20261209/manifest.json), artifact catalog and deletion ledger. Older notes have stable English filenames, with original-name mappings retained for provenance. Historical compressed source bundles are audit material, not the active codebase.

Source: [H-JEPA](https://github.com/kevinghst/H-JEPA), [BRUCE](https://wiki.bruce-op.com/index.php/Main_Page). Upstream licenses and copyright notices are retained in `code/`. GitHub publication is outside this cleanup; no new repository was published.
