"""Self-supervised option-conditioned route forecasts, no success-label loss.

Known options execute the same frozen rule feedback controller. Fine forecasts
cover0.5..4s, coarse forecasts5/7.5/10s. Raw termination truncates supervision;
missing futures are never synthesized. Old real data is shared-sensor auxiliary.
"""

from tools.project_paths import relocate as relocate_recorded_paths
import argparse
import json
from pathlib import Path
import numpy as np
import torch
import bruce_step_worldmodel as w

SCHEMA = 'fixed_feedback_macro_route24_v1'
TIMES = {2: np.arange(.5, 4.01, .5, dtype=np.float32),
         3: np.array([5., 7.5, 10.], dtype=np.float32)}


def actions(config, origin):
    result = np.zeros((2, 24), dtype=np.float32)
    result[:, 6:14] = [float(config.pre_balance_height_change_m) + .383,
        1., .5, 0., .4, .01, .045, 0.]
    result[0, 15] = 1.; result[1, 14] = 1.
    result[:, 16:21] = [config.near-origin[0], config.near+config.depth-origin[0],
        config.obstacle_y_min-origin[1], config.obstacle_y_max-origin[1], config.height]
    result[:, 21:24] = [1.2, 20., float(getattr(config, 'bypass_side_padding_m', .035))]
    return result


def route_score(predictions, option_actions):
    """Frozen observation-space costs; neither height threshold nor outcome head."""
    costs = []
    for level in (2, 3):
        p = predictions[level]
        feet = p[..., 31:37].reshape(*p.shape[:-1], 2, 3)
        a = option_actions
        overlap = ((feet[..., 0]+.056 > a[None, :, None, None, 16]) &
            (feet[..., 0]-.042 < a[None, :, None, None, 17]) &
            (feet[..., 1]+.013 > a[None, :, None, None, 18]) &
            (feet[..., 1]-.013 < a[None, :, None, None, 19]) &
            (feet[..., 2] < a[None, :, None, None, 20]+.003))
        collision = overlap.any(-1).mean(-1)
        tilt = np.maximum(.98-p[..., 39], 0.).max(-1)/.02
        rate = np.maximum(np.abs(p[..., 10:20]).max((-1, -2))-8., 0.)/2.
        progress = np.minimum(feet[:, :, -1, :, 0].min(-1), a[None, :, 17]+.06)
        costs.append(12.*collision + 3.*tilt + rate - 2.*progress)
    per_seed = np.mean(costs, axis=0)
    return per_seed.mean(0)+per_seed.std(0), per_seed.std(0)


class Runtime:
    def __init__(self, folder, architecture):
        orig_schema, orig_times = w.SCHEMA, w.TIMES
        w.SCHEMA = SCHEMA; w.TIMES = TIMES
        try:
            protocol = relocate_recorded_paths(json.loads((Path(folder)/'protocol.json').read_text()))
            if protocol.get('schema') != SCHEMA: raise ValueError('Wrong route model schema')
            self.model = w.StepRuntime(folder, architecture)
        finally:
            w.SCHEMA, w.TIMES = orig_schema, orig_times

    def forecast(self, context, proprio, pixels, candidates):
        return self.model.forecast(context, proprio, pixels, candidates)


def prepare(out, collection):
    cases = relocate_recorded_paths(json.loads((collection/'protocol.json').read_text()))['cases']
    summary = relocate_recorded_paths(json.loads((collection/'summary.json').read_text()))
    if summary['software_errors'] or not summary['source_integrity']: raise ValueError('Invalid collection')
    train = {c['seed'] for c in cases if c['split']=='train'}
    val = {c['seed'] for c in cases if c['split']=='val'}
    if train & val: raise ValueError('Seed leakage')
    parents = {}; audit = []
    for architecture in ('hierarchy', 'flat'):
        parent, artifact, device, parents[architecture] = w.load_parent(architecture)
        records = {s: {l: [] for l in TIMES} for s in ('train', 'val')}
        for case in cases:
            run = Path(case['run']); event = relocate_recorded_paths(json.loads((run/'macro_route_decisions.jsonl').read_text().splitlines()[0]))
            context = dict(np.load(run/'macro_route_000.npz'))
            observations = np.load(run/'step_observations.npz')
            zcontext = w.encode(parent, artifact, device, context['pixels'], context['proprio'], architecture)
            for level, times in TIMES.items():
                target_clock = event['clock'] + times
                ids = np.searchsorted(observations['clock'], target_clock)
                mask = ids < len(observations['clock'])
                ids = np.clip(ids, 0, len(observations['clock'])-1)
                mask &= abs(observations['clock'][ids]-target_clock) < .025
                if not mask.any(): continue
                z = w.encode(parent, artifact, device, observations['pixels'][ids],
                    observations['proprio'][ids], architecture)[level].cpu().numpy()
                physical = w.localize(observations['state'][ids], context['origin'])
                target = np.c_[z, physical]; target[~mask] = 0.
                records[case['split']][level].append(dict(context=torch.from_numpy(context['context']),
                    latent=zcontext[level].cpu(), action=torch.from_numpy(context['actions'][event['selected']]),
                    target=torch.from_numpy(target), mask=torch.from_numpy(mask),
                    seed=torch.tensor(case['seed']), step=torch.tensor(0)))
            if architecture == 'hierarchy': audit.append(dict(case, labels_not_used_for_loss=True))
        folder = out/architecture; folder.mkdir()
        for split, levels in records.items():
            if any(not v for v in levels.values()): raise ValueError('Missing route horizon coverage')
            torch.save({l: {k: torch.stack([r[k] for r in rows]) for k in rows[0]}
                for l, rows in levels.items()}, folder/f'{split}.pt')
        del parent; torch.cuda.empty_cache()
    auxiliary, aux_audit = w.auxiliary_data(torch.device('cpu'))
    torch.save(auxiliary, out/'auxiliary.pt')
    (out/'data_audit.json').write_text(json.dumps(dict(parent=parents, episodes=audit,
        auxiliary=aux_audit, self_supervised_future_only=True, fixed_rule_feedback_options=True,
        no_success_label_loss=True, no_terminal_padding=True), indent=2)+'\n')


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--out', type=Path, required=True)
    parser.add_argument('--collection', type=Path, required=True)
    parser.add_argument('--updates', type=int, default=600)
    args = parser.parse_args(); out = args.out.resolve()
    if not out.is_relative_to((w.ROOT).parent) or not torch.cuda.is_available(): raise ValueError('Private CUDA/workspace required')
    out.mkdir(exist_ok=False); torch.set_num_threads(2); w.SCHEMA=SCHEMA; w.TIMES=TIMES
    protocol = relocate_recorded_paths(json.loads((args.collection/'protocol.json').read_text()))
    paths = [Path(__file__), Path(w.__file__), args.collection/'protocol.json', args.collection/'summary.json',
        w.T/'offline_motor_sensor_v1/motor_sensor.h5']
    for c in protocol['cases']:
        run=Path(c['run']); paths += [run/n for n in ('macro_route_decisions.jsonl','macro_route_000.npz','step_observations.npz','result.json')]
    hashes={str(p): w.sha(p) for p in paths}
    (out/'protocol.json').write_text(json.dumps(dict(schema=SCHEMA, frozen_sha256=hashes,
        collection=str(args.collection), updates=args.updates, seeds=[42,43,44],
        times={str(k):v.tolist() for k,v in TIMES.items()}, equal_predictor_capacity=True,
        frozen_parent_seed42=True, readout_seed_replicates=True, no_success_label_loss=True,
        macro_executor='Fixed rule feedback for both options;no unknown learned micro choices',
        PPO=False, hardware=False, whole_project_complete=False), indent=2)+'\n')
    prepare(out, args.collection)
    rows=[w.train(out,a,m,s,args.updates) for s in (42,43,44)
        for a in ('hierarchy','flat') for m in ('mixed','sim_only')]
    changed=[p for p,h in hashes.items() if w.sha(Path(p))!=h]
    (out/'summary.json').write_text(json.dumps(dict(results=rows, all_arms_complete=True,
        frozen_input_integrity=not changed, changed=changed), indent=2)+'\n')
    if changed: raise ValueError('Frozen input changed')


if __name__=='__main__': main()
