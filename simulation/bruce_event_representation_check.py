"""Frozen-representation sensitivity, train-only scaled readouts, matched controls."""

from tools.project_paths import relocate as relocate_recorded_paths
import argparse
import copy
import json
from pathlib import Path
import shutil

import numpy as np
import torch

import bruce_step_worldmodel as w
from bruce_contact_event_model import features, fit
from bruce_contact_event_scale_check import rescale
from bruce_contact_event_verification import write, sha

ROOT = Path(__file__).resolve().parents[1]
P = ROOT.parent/'results/experiments/bruce_hjepa_finish_20261206'


def rank_statistics(values):
    x = np.asarray(values, dtype='f8')
    centered = x - x.mean(0)
    singular = np.linalg.svd(centered, compute_uv=False)
    power = singular**2
    if power.sum() == 0:
        effective = 0.
    else:
        probability = power / power.sum()
        effective = float(np.exp(-np.sum(probability * np.log(probability + 1e-300))))
    return dict(samples=len(x), dimensions=x.shape[1], effective_covariance_rank=effective,
                centered_RMS=float(np.sqrt(np.mean(centered**2))),
                mean_dimension_std=float(x.std(0).mean()),
                singular_values=singular.tolist())


def head_fit(rows, folder, original_card, scaled):
    folder.mkdir(exist_ok=False)
    if scaled:
        data, scale, diagnostics = rescale(rows)
    else:
        data, scale, diagnostics = rows, np.ones((4, 336)), []
    metrics = fit(data, folder / 'hierarchy.npz')
    head = dict(np.load(folder / 'hierarchy.npz'))
    head['mean'] /= scale
    head['std'] /= scale
    np.savez_compressed(folder / 'hierarchy.npz', **head)
    card = copy.deepcopy(original_card)
    card.update(metrics={'hierarchy': metrics}, new_feature_scaling=scaled,
                feature_scale_diagnostics=diagnostics, data_role='Development fitting only')
    write(folder / 'protocol.json', card)
    return metrics


def prepare(study, out):
    out.mkdir(exist_ok=False)
    torch.set_num_threads(1)
    original = relocate_recorded_paths(json.loads((study / 'event_models/protocol.json').read_text()))
    rows = torch.load(study / 'event_models/hierarchy_events.pt', weights_only=False)
    frozen = {str(p): sha(p) for p in [Path(__file__), study / 'event_models/protocol.json',
               study / 'event_models/hierarchy_events.pt', study / 'event_models/flat_events.pt']}
    parent, artifact, device, parent_card = w.load_parent('hierarchy')
    frozen[parent_card['path']] = parent_card['sha256']
    l1_rows, sensitivities = [], []
    # Deterministic coverage across source runs, never chosen using outcomes.
    source_decisions = {}
    for row in rows:
        source_decisions.setdefault(row['run'], []).append(row['decision'])
    probe_decisions = {}
    for run, decisions in source_decisions.items():
        decisions = sorted(set(decisions))
        probe_decisions[run] = {decisions[0], decisions[len(decisions)//2], decisions[-1]}
    gathered = {1: [], 2: [], 3: []}
    for i, row in enumerate(rows):
        path = Path(row['run']) / f"step_decision_{row['decision']:03d}.npz"
        frozen[str(path)] = sha(path)
        d = dict(np.load(path))
        z1 = w.encode(parent, artifact, device, d['pixels'], d['proprio'], 'flat')[2].cpu().numpy()
        transformed = np.stack([features(d['context'], z1, row['x'][j, -24:])[0] for j in range(4)])
        if not np.array_equal(transformed[:, :120], row['x'][:, :120]):
            raise ValueError('Matched L1 comparison changed physical observations')
        l1_rows.append(dict(row, x=transformed))
        # Rank must cover the complete decision distribution, not just nearly
        # identical initial standing images across episodes.
        gathered[1].append(z1[-1])
        gathered[2].append(row['x'][0, 248:312])
        gathered[3].append(row['x'][3, 248:312])
        if row['decision'] not in probe_decisions[row['run']]:
            continue
        base = w.encode(parent, artifact, device, d['pixels'], d['proprio'], 'hierarchy')
        base = {1: z1, **{k: v.cpu().numpy() for k, v in base.items()}}
        rng = np.random.default_rng(417 + i)
        noisy = np.clip(d['pixels'].astype('f4') + rng.normal(0, 2, d['pixels'].shape), 0, 255).astype('uint8')
        probes = {
            'same_input': (d['pixels'], d['proprio']),
            'black_image': (np.zeros_like(d['pixels']), d['proprio']),
            'reverse_image_history': (d['pixels'][::-1].copy(), d['proprio']),
            'image_noise_2_uint8_std': (noisy, d['proprio']),
            'constant_proprio_history': (d['pixels'], np.repeat(d['proprio'][-1:], len(d['proprio']), axis=0)),
        }
        for name, (pixels, proprio) in probes.items():
            high = w.encode(parent, artifact, device, pixels, proprio, 'hierarchy')
            low = w.encode(parent, artifact, device, pixels, proprio, 'flat')[2].cpu().numpy()
            changed = {1: low, **{k: v.cpu().numpy() for k, v in high.items()}}
            sensitivities.append(dict(run=row['run'], decision=row['decision'], split=row['split'], probe=name,
                levels={str(k): dict(delta_RMS=float(np.sqrt(np.mean((changed[k]-base[k])**2))),
                                    max_abs_delta=float(np.max(np.abs(changed[k]-base[k]))))
                        for k in base}))
    rank = {str(k): rank_statistics(v) for k, v in gathered.items()}
    del parent
    torch.cuda.empty_cache()
    metrics = {}
    models = out / 'models'
    models.mkdir()
    for name, source, scaled in [('scaled_h', rows, True), ('scaled_l1', l1_rows, True)]:
        metrics[name] = head_fit(source, models / name, original, scaled)
    physical = copy.deepcopy(rows)
    for row in physical:
        row['x'][:, 120:312] = 0
    metrics['physical_h'] = head_fit(physical, models / 'physical_h', original, False)
    for name in ['original_h', 'fixed_h', 'rule']:
        folder = models / name
        folder.mkdir()
        shutil.copy2(study / 'event_models/protocol.json', folder / 'protocol.json')
        shutil.copy2(study / 'event_models/hierarchy.npz', folder / 'hierarchy.npz')
    flat_rows = torch.load(study / 'event_models/flat_events.pt', weights_only=False)
    flat_folder = models / 'scaled_flat'
    flat_folder.mkdir()
    data, scale, diagnostics = rescale(flat_rows)
    metrics['scaled_flat'] = fit(data, flat_folder / 'flat.npz')
    head = dict(np.load(flat_folder / 'flat.npz'))
    head['mean'] /= scale
    head['std'] /= scale
    np.savez_compressed(flat_folder / 'flat.npz', **head)
    write(flat_folder / 'protocol.json', dict(original, metrics={'flat': metrics['scaled_flat']},
            feature_scale_diagnostics=diagnostics))
    torch.save(l1_rows, out / 'matched_L1_development_rows.pt')
    if any(sha(Path(path)) != digest for path, digest in frozen.items()):
        raise ValueError('Frozen development inputs changed')
    write(out / 'report.json', dict(rank_by_level=rank, sensitivity=sensitivities, metrics=metrics,
        parent=parent_card, frozen_sha256=frozen, source_runs=len(source_decisions),
        rank_scope='Last frame of every event-eligible decision window; full phase distribution',
        sensitivity_scope='First, middle and last available decisions of each source run',
        no_backbone_retraining=True, readout_seed_groups_not_independent_backbones=True,
        input_sensitivity_is_not_causal_control_benefit=True, development_only=True,
        fit_uses_no_outcome_labels=True, PPO=False, hardware=False))
    print(json.dumps({'stage': 'representation_check_and_fitting_complete', 'source_runs': len(source_decisions)}), flush=True)


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--study', type=Path, required=True)
    parser.add_argument('--out', type=Path, required=True)
    args = parser.parse_args()
    prepare(args.study.resolve(), args.out.resolve())
