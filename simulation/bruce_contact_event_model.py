"""Observed contact-event targets on frozen H-JEPA representations.

This opt-in readout predicts the next four *observed* stable support changes,
not four equally spaced frames. Unknown later decisions and termination censor
targets. It is a small event-readout experiment, not a full H-JEPA reproduction.
"""

from tools.project_paths import relocate as relocate_recorded_paths
import argparse
import json
from pathlib import Path
import numpy as np
import torch
import bruce_step_worldmodel as w
from bruce_common_capture_skill_data import normalize_actions, semantic_boundaries, next_unknown_clock

ROOT = Path(__file__).resolve().parents[1]
SCHEMA = 'observed_contact_event_forecast_v1'
EVENTS = 4


def stable_changes(clocks, states, dwell=.04):
    """Confirm a contact change after dwell; timestamp is confirmation, not onset.

    Detection uses only sensor contact bits, never phase labels or contact forces.
    Offline and runtime share the same confirmation clock convention.
    """
    detector = ContactMonitor(dwell)
    events = []
    for i, (clock, state) in enumerate(zip(clocks, states)):
        event = detector.observe(float(clock), np.asarray(state)[23:25])
        if event is not None:
            events.append(dict(index=i, clock=float(clock), before=event['before'], after=event['after']))
    return events


class ContactMonitor:
    def __init__(self, dwell=.04):
        self.dwell = dwell
        self.stable = self.pending = self.since = None

    def observe(self, clock, contacts):
        bits = tuple(bool(v > .5) for v in contacts)
        if self.stable is None:
            self.stable = bits
            return None
        if bits == self.stable:
            self.pending = self.since = None
            return None
        if bits != self.pending:
            self.pending, self.since = bits, clock
        if clock - self.since < self.dwell - 1e-7:
            return None
        before = self.stable
        self.stable = bits
        self.pending = self.since = None
        return dict(clock=clock, before=list(before), after=list(bits))


def event_targets(clocks, states, events, decision_clock, boundary_clock, origin, horizon=3.2):
    targets = np.zeros((EVENTS, 41), dtype='f4')
    mask = np.zeros(EVENTS, dtype=bool)
    eligible = [e for e in events if decision_clock + 1e-7 < e['clock']
                < min(boundary_clock, decision_clock + horizon + 1e-7)]
    for j, e in enumerate(eligible[:EVENTS]):
        targets[j, 0] = e['clock'] - decision_clock
        targets[j, 1:] = w.localize(states[e['index']], origin)
        mask[j] = True
    return targets, mask


def features(context, latent, actions):
    """Same causal history and known 24-D action descriptor as the fixed heads."""
    context = np.asarray(context, dtype='f4')
    latent = np.asarray(latent, dtype='f4')
    actions = np.atleast_2d(np.asarray(actions, dtype='f4'))
    history = np.r_[context[[0, 4, 8]].reshape(-1), latent[[0, 4, 8]].reshape(-1)]
    return np.c_[np.repeat(history[None], len(actions), axis=0), actions]


def prepare(common_models, out):
    protocol = relocate_recorded_paths(json.loads((common_models / 'protocol.json').read_text()))
    cases = []
    hashes = {str(common_models / 'protocol.json'): w.sha(common_models / 'protocol.json')}
    for collection in map(Path, protocol['collections']):
        p = collection / 'protocol.json'
        hashes[str(p)] = w.sha(p)
        cases.extend(relocate_recorded_paths(json.loads(p.read_text()))['cases'])
    # Original source runs are the grouping unit; never split neighboring frames.
    seen = {}
    for case in cases:
        path = str(Path(case['run']).resolve())
        if path in seen and seen[path]['split'] != case['split']:
            raise ValueError('A source run crosses partitions')
        seen[path] = case
    cases = list(seen.values())
    if {c['seed'] for c in cases if c['split'] == 'train'} & {c['seed'] for c in cases if c['split'] == 'val'}:
        raise ValueError('Source seed leakage')
    audit, parents = [], {}
    for architecture in ('hierarchy', 'flat'):
        parent, artifact, device, parents[architecture] = w.load_parent(architecture)
        rows = []
        for case in cases:
            run = Path(case['run'])
            raw = dict(np.load(run / 'step_observations.npz'))
            events = [json.loads(line) for line in (run / 'step_decisions.jsonl').read_text().splitlines()]
            args = relocate_recorded_paths(json.loads(Path(case['arguments']).read_text()))
            result = relocate_recorded_paths(json.loads((run / 'result.json').read_text()))
            descriptors = [normalize_actions(np.load(run / f'step_decision_{i:03d}.npz')['actions'], e, args)[e['selected']]
                           for i, e in enumerate(events)]
            boundaries = semantic_boundaries(events, descriptors, result)
            changes = stable_changes(raw['clock'], raw['state'])
            counts = np.zeros(EVENTS, dtype=int)
            for index, event in enumerate(events):
                d = dict(np.load(run / f'step_decision_{index:03d}.npz'))
                action = normalize_actions(d['actions'], event, args)[event['selected']]
                boundary = next_unknown_clock(index, events, boundaries, raw['clock'][-1])
                horizon = .96 if np.allclose(action[7:10], 0.) and action[15] > .5 else 3.2
                target, mask = event_targets(raw['clock'], raw['state'], changes, event['clock'], boundary, d['origin'], horizon)
                if not mask.any():
                    continue
                z = w.encode(parent, artifact, device, d['pixels'], d['proprio'], architecture)
                x = np.stack([features(d['context'], z[2 if j < 2 else 3].cpu().numpy(), action)[0]
                              for j in range(EVENTS)])
                rows.append(dict(x=x, y=target, mask=mask, split=case['split'], seed=case['seed'],
                                 run=str(run), decision=index))
                counts += mask
            if architecture == 'hierarchy':
                audit.append(dict(run=str(run), split=case['split'], seed=case['seed'],
                    observed_contact_changes=len(changes), target_counts=counts.tolist(),
                    recorded_success=result['success'], success_labels_used_for_fit=False))
                for name in ['step_observations.npz', 'step_decisions.jsonl', 'result.json']:
                    hashes[str(run / name)] = w.sha(run / name)
                for p in run.glob('step_decision_*.npz'):
                    hashes[str(p)] = w.sha(p)
                hashes[str(Path(case['arguments']))] = w.sha(Path(case['arguments']))
        torch.save(rows, out / f'{architecture}_events.pt')
        del parent
        torch.cuda.empty_cache()
    return dict(episodes=audit, parent=parents, frozen_sha256=hashes)


def design(x, mean, std):
    return np.c_[(x - mean) / std, np.ones(len(x))]


def fit(rows, path):
    """Seed-grouped bootstrap ridge; train-only scales, validation-only residuals."""
    tx = np.stack([r['x'] for r in rows if r['split'] == 'train']).astype('f8')
    ty = np.stack([r['y'] for r in rows if r['split'] == 'train']).astype('f8')
    tm = np.stack([r['mask'] for r in rows if r['split'] == 'train'])
    ts = np.array([r['seed'] for r in rows if r['split'] == 'train'])
    vx = np.stack([r['x'] for r in rows if r['split'] == 'val']).astype('f8')
    vy = np.stack([r['y'] for r in rows if r['split'] == 'val']).astype('f8')
    vm = np.stack([r['mask'] for r in rows if r['split'] == 'val'])
    means, stds, ym, ys, coefs, calibration, metrics = [], [], [], [], [], [], []
    for j in range(EVENTS):
        x, y, seeds = tx[tm[:, j], j], ty[tm[:, j], j], ts[tm[:, j]]
        if len(np.unique(seeds)) < 3 or vm[:, j].sum() < 3:
            raise ValueError(f'Insufficient observed-event coverage at event{j+1}')
        mean, std = x.mean(0), x.std(0).clip(.05)
        ymean, ystd = y.mean(0), y.std(0).clip(.01)
        a = design(x, mean, std)
        coefficients = []
        for seed in (42, 43, 44):
            rng = np.random.default_rng(seed)
            groups = {s: rng.exponential() + .1 for s in np.unique(seeds)}
            weights = np.array([groups[s] for s in seeds])
            gram = a.T @ (weights[:, None] * a)
            penalty = np.eye(gram.shape[0]) * 10.
            penalty[-1, -1] = 1e-8
            coefficients.append(np.linalg.solve(gram + penalty, a.T @ (weights[:, None] * ((y-ymean)/ystd))))
        coefficients = np.stack(coefficients)
        val = design(vx[vm[:, j], j], mean, std)
        prediction = val @ coefficients.mean(0) * ystd + ymean
        truth = vy[vm[:, j], j]
        error = np.abs(prediction - truth)
        # Descriptive margins with session dependence; no probability guarantee.
        residual = np.quantile(error, .9, axis=0)
        means.append(mean); stds.append(std); ym.append(ymean); ys.append(ystd)
        coefs.append(coefficients); calibration.append(residual)
        feet = prediction[:, 32:38] - truth[:, 32:38]
        metrics.append(dict(event=j+1, train_windows=len(x), train_seed_groups=len(np.unique(seeds)),
            val_windows=len(val), time_MAE_s=float(error[:, 0].mean()),
            foot_RMSE_m=float(np.sqrt(np.mean(feet.reshape(-1, 2, 3)**2)*3)),
            contact_accuracy=float(np.mean((prediction[:, 24:26] > .5) == (truth[:, 24:26] > .5))),
            validation_abs_residual90=residual.tolist()))
    np.savez_compressed(path, mean=means, std=stds, ymean=ym, ystd=ys,
                        coefficients=coefs, calibration=calibration)
    return metrics


class EventRuntime:
    def __init__(self, folder, architecture, parent_metadata):
        card = relocate_recorded_paths(json.loads((Path(folder) / 'protocol.json').read_text()))
        if card['schema'] != SCHEMA or not w.same_parent_artifact(card['audit']['parent'][architecture], parent_metadata):
            raise ValueError('Contact model/parent mismatch')
        self.head = dict(np.load(Path(folder) / f'{architecture}.npz'))

    def forecast(self, context, latent, actions):
        h = self.head
        values = []
        for j in range(EVENTS):
            x = features(context, latent[2 if j < 2 else 3], actions)
            a = design(x, h['mean'][j], h['std'][j])
            y = np.einsum('nf,sfk->snk', a, h['coefficients'][j]) * h['ystd'][j] + h['ymean'][j]
            values.append(y)
        return np.stack(values, axis=2)  # bootstrap,candidate,event,time+state

    def score(self, predictions):
        state = predictions[..., 1:]
        tilt = np.sum((state[..., 37:39] / .08)**2, axis=-1)
        rate = np.maximum(np.abs(state[..., 10:20]).max(-1)-8., 0.)**2 / 4.
        per_head = .2 * tilt.mean(-1) + .1 * rate.mean(-1)
        return per_head.mean(0) + per_head.std(0)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--common-models', type=Path, required=True)
    parser.add_argument('--out', type=Path, required=True)
    args = parser.parse_args()
    out = args.out.resolve()
    if not out.is_relative_to((ROOT).parent):
        raise ValueError('Workspace output required')
    out.mkdir(parents=True, exist_ok=False)
    torch.set_num_threads(2)
    audit = prepare(args.common_models.resolve(), out)
    metrics = {architecture: fit(torch.load(out / f'{architecture}_events.pt', weights_only=False), out / f'{architecture}.npz')
               for architecture in ('hierarchy', 'flat')}
    changed = [p for p, digest in audit['frozen_sha256'].items() if w.sha(Path(p)) != digest]
    if changed:
        raise ValueError(f'Changed sources: {changed}')
    card = dict(schema=SCHEMA, audit=audit, metrics=metrics, source_sha256=w.sha(Path(__file__)),
        targets='Next four40ms-confirmed observed contact changes, relative event time plus40 observed states',
        feature_schema='3causal_frames_of_context40_and_frozen_latent64_plus_known_action24',
        kind_scope='Censored at next unknown semantic action and original horizon limit',
        frozen_parent=True, original_fixed_time_models_unchanged=True,
        new_real_data=False, real_auxiliary='Inherited existing mixed-domain base readout remains active in simulation;event heads fit simulation events only',
        confidence='90th validation absolute residual; descriptive, not certified probability',
        no_terminal_padding=True, no_success_label_loss=True, PPO=False, hardware=False)
    (out / 'protocol.json').write_text(json.dumps(card, indent=2) + '\n')
    print(json.dumps(dict(stage='completed', metrics=metrics)), flush=True)


if __name__ == '__main__':
    main()
