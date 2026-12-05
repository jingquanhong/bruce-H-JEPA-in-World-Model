"""Paired physics branches with pre-action, feedback-coupled model forecasts.

This is an evaluation instrument, not a new planner or training routine. Both
physical branches use the frozen v4 controller. Predictions are generated before
the branch is committed, using one causal history and cloned task machines.
"""
import hashlib
import json
import sys
import time
from pathlib import Path

import numpy as np

import run_late_strategy_sim as late
import run_typed_strategy_sim as worker
from hjepa_online_clearance import OnlineClearanceSupervisor
from hjepa_predictive_feedback import coupled_candidates, lift_selection_due

ROOT = Path(__file__).resolve().parents[3]
T = ROOT / 'output/bruce_hjepa_thesis_20261204'
MODELS = {
    'short_hierarchy': ('multistrategy_hierarchy', 3, 12),
    'short_flat': ('multistrategy_flat', 1, 12),
    'long_hierarchy': ('mujoco_hierarchy_long', 3, 48),
    'long_flat': ('mujoco_flat_long', 1, 48),
}


class ForecastProbe(late.LateForcedSelector):
    observe = OnlineClearanceSupervisor.observe

    def __init__(self, checkpoint, experiment, out, obstacle, estimate, config):
        from collections import deque
        super().__init__(checkpoint, experiment, out, obstacle, estimate, config)
        self.estimate = estimate
        self.pixels = deque(maxlen=9)
        self.proprio = deque(maxlen=9)
        self.actions = deque(maxlen=8)
        self.previous_time = None

    def choose(self, tasks, est, state, clock):
        if self.done or tasks.plan is None:
            return
        if not lift_selection_due(tasks.plan_clock, tasks.plan.ends[0], .08, tasks.config.feedback_prediction_ms):
            return
        obs = dict(pixels=np.asarray(self.pixels), proprio=np.asarray(self.proprio))
        past = np.asarray(self.actions)
        if len(obs['proprio']) != 9 or past.shape != (8, 130):
            raise ValueError('Incomplete causal decision history')
        np.savez_compressed(self.out / 'forecast_input.npz', **obs, past_actions=past)
        # Only one member computes both hypothetical branches. The other
        # records its history so exact same-prefix equivalence can be audited.
        if self.config.typed_force_strategy == 'cross':
            self.forecast(tasks, clock, obs, past)
        super().choose(tasks, est, state, clock)

    def forecast(self, tasks, clock, obs, past):
        import torch
        import bruce_hjepa as b
        from bruce_geometry_decoder import decode_latent_geometry, constant_velocity_geometry
        torch.set_num_threads(2)
        report = dict(clock_s=clock, plan_clock_s=tasks.plan_clock, models={},
                      future_physics_used=False, recorded_future_commands_used=False,
                      outcome_labels_used=False, selection='forced physical bank; forecasts do not select execution',
                      different_long_short_training_lineages=True)
        arrays = {'constant_velocity': constant_velocity_geometry(obs['proprio'][-1], 48)}
        for name, (folder, level, horizon) in MODELS.items():
            started = time.perf_counter()
            checkpoint = T / 'models' / folder / f'l{level}_seed42/last.pt'
            model, cfg, artifact, device, _ = b.load_checkpoint(checkpoint)
            sha = b.digest(checkpoint)
            aux = torch.load(checkpoint.parent / 'probes.pt', map_location='cpu', weights_only=False)
            if aux['checkpoint_sha256'] != sha:
                raise ValueError('Stale physical readout')
            decoders = None
            if horizon == 48 and level > 1:
                decoded = torch.load(checkpoint.parent / 'hierarchy_state_decoders.pt', map_location='cpu', weights_only=False)
                if decoded['checkpoint_sha256'] != sha or not decoded['train_only_fit']:
                    raise ValueError('Invalid coarse-state readout')
                decoders = decoded['decoders']
            entries = {}
            for strategy in ('cross', 'bypass'):
                try:
                    clone = tasks.strategy_candidate(strategy)
                    action, prediction = coupled_candidates(b, model, cfg, artifact, device, obs, past,
                        clone, self.estimate, clock, [dict(clearance=None, bias=[0., 0.])],
                        horizon=horizon, state_decoders=decoders)
                    if not all(np.isfinite(v).all() for v in prediction.values()):
                        raise ValueError('Nonfinite forecast')
                    prefix = f'{name}__{strategy}__'
                    arrays[prefix + 'action'] = action[0]
                    arrays[prefix + 'kinematic_geometry'] = decode_latent_geometry(prediction[1], cfg, artifact)[0]
                    arrays[prefix + 'coarse_geometry'] = b.apply_probe(prediction[level][0], aux['probes'][level])
                    for k, value in prediction.items():
                        arrays[prefix + f'level{k}'] = value[0]
                    entries[strategy] = dict(valid=True, fine_steps=len(prediction[1][0]),
                        coarse_steps=len(prediction[level][0]), coarse_dt_s=.02 * 2**(level-1),
                        swing_control_ticks=int(np.count_nonzero(action[0].reshape(horizon, 10, 13)[..., 0])))
                except (ValueError, RuntimeError) as error:
                    entries[strategy] = dict(valid=False, error_type=type(error).__name__, reason=str(error))
            report['models'][name] = dict(checkpoint=str(checkpoint), checkpoint_sha256=sha,
                training_summary=json.loads((checkpoint.parent / 'training_summary.json').read_text()),
                horizon_s=horizon * .02, levels=level, strategies=entries,
                wall_s=time.perf_counter() - started)
            del model
            torch.cuda.empty_cache()
        np.savez_compressed(self.out / 'counterfactual_forecasts.npz', **arrays)
        (self.out / 'counterfactual_forecasts.json').write_text(json.dumps(report, indent=2) + '\n')


if __name__ == '__main__':
    worker.TypedStrategyTasks = late.SharedTransferTasks
    worker.RuleSelector = ForecastProbe
    args = sys.argv
    out = Path(args[args.index('--out') + 1])
    data = Path(__file__).read_bytes()
    try:
        worker.main()
    finally:
        if (out / 'result.json').exists():
            path = out / 'result.json'
            result = json.loads(path.read_text())
            result['strategy']['decision_profile'] = 'v4_shared_transfer_counterfactual_probe'
            result['source_sha256'][str(Path(__file__))] = hashlib.sha256(data).hexdigest()
            (out / 'source_snapshot' / Path(__file__).name).write_bytes(data)
            path.write_text(json.dumps(result, indent=2) + '\n')
