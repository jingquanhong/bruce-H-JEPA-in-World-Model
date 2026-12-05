"""Separate one-step model error from autonomous rollout drift on existing val.

Teacher forcing intentionally reads true future observations as history ONLY
for an offline diagnostic. It is never an online planner or success result.
"""
import json
import sys
from pathlib import Path
import h5py
import numpy as np
import torch

ROOT = Path(__file__).resolve().parents[1]
T = ROOT / 'output/bruce_hjepa_thesis_20261204'
sys.path[:0] = [str(ROOT / 'scripts'), str(ROOT / 'scripts/data/bruce')]
import bruce_hjepa as b
from observed_geometry_grounding import foot_centers


def main():
    out = T / 'hierarchy_rollout_diagnosis_v1'
    out.mkdir(exist_ok=False)
    root = T / 'physical_hierarchy_worldmodels_v2'
    sources = json.loads((root / 'macro_sources.json').read_text())
    sources = [s for s in sources if s['split'] == 'val' and s['source_episode'] >= 206]
    records = []
    torch.set_num_threads(2)
    with h5py.File(root / 'data/bruce_val.h5') as data:
        for name, levels in [('hierarchy', 3), ('flat', 1)]:
            path = root / name / f'l{levels}_seed42/last.pt'
            model, cfg, artifact, device, _ = b.load_checkpoint(path)
            stats = artifact['stats']['proprio']
            mean = torch.as_tensor(stats['mean'], device=device)
            std = torch.as_tensor(stats['std'], device=device).clamp_min(1e-6)
            for source in sources:
                offset = int(data['ep_offset'][source['episode']])
                start = offset + 137  # known9 states end at2.9s
                batch = dict(pixels_level1=torch.from_numpy(data['pixels'][start:start+57]).permute(0, 3, 1, 2)[None],
                    proprio_level1=torch.from_numpy(data['proprio'][start:start+57])[None],
                    action_level1=torch.from_numpy(data['action'][start:start+57])[None])
                if batch['proprio_level1'].shape[1] != 57:
                    raise ValueError('No terminal padding allowed')
                normalized = b.normalize(batch, artifact, device)
                lengths = [model.get_level(k).target_length for k in range(1, levels+1)]
                try:
                    for k in range(1, levels+1):
                        model.get_level(k).target_length = None
                    with torch.no_grad():
                        encoded = model.encode_hierarchical(normalized, sparse_level1_encode=False)
                finally:
                    for k, length in enumerate(lengths, 1):
                        model.get_level(k).target_length = length
                for level in range(1, levels+1):
                    stride = 2**(level-1)
                    known = 8//stride + 1
                    history = int(cfg[f'level{level}'].wm.history_size)
                    steps = min(int(cfg[f'level{level}'].wm.rollout_n), 48//stride)
                    z, action = encoded[f'embed_{level}'], encoded[f'action_{level}']
                    target_raw = batch['proprio_level1'].to(device)[:, 8+stride:8+stride*(steps+1):stride]
                    for mode in ('autoregressive', 'teacher_forced_diagnostic', 'persistence'):
                        predictions = []
                        roll = z[:, :known]
                        with torch.no_grad():
                            for step in range(steps):
                                end = known-1+step
                                if mode == 'teacher_forced_diagnostic':
                                    context = z[:, end-history+1:end+1]
                                else:
                                    context = roll[:, -history:]
                                if mode == 'persistence':
                                    prediction = z[:, known-1:known]
                                else:
                                    prediction = model.get_level(level).predict(context, action[:, end-history+1:end+1])[:, -1:]
                                predictions.append(prediction)
                                roll = torch.cat([roll, prediction], 1)
                            raw = torch.cat(predictions, 1)[..., -35:] * std + mean
                            delta = foot_centers(raw) - foot_centers(target_raw)
                            per_step_mse = delta.square().sum(-1)[0].cpu().numpy()
                        records.append(dict(model=name, level=level, source_episode=source['source_episode'], strategy=source['strategy'],
                            mode=mode, horizon_s=steps*stride*.02, per_step_foot_squared_error_m2=per_step_mse.tolist(),
                            contact_correct=int(((raw[...,30:32]>.5)==(target_raw[...,30:32]>.5)).sum()), contact_total=2*steps,
                            future_observations_as_history=(mode=='teacher_forced_diagnostic')))
            del model
            torch.cuda.empty_cache()
    metrics = {}
    for name, levels in [('hierarchy', 3), ('flat', 1)]:
        for level in range(1, levels+1):
            for mode in ('autoregressive', 'teacher_forced_diagnostic', 'persistence'):
                selected = [r for r in records if r['model']==name and r['level']==level and r['mode']==mode]
                errors = np.asarray([r['per_step_foot_squared_error_m2'] for r in selected])
                feet = np.sqrt(errors.mean((0,1)))
                metrics[f'{name}/L{level}/{mode}'] = dict(max_foot_RMSE_m=float(feet.max()),
                    foot_RMSE_m=feet.tolist(), last_step_max_foot_RMSE_m=float(np.sqrt(errors[:,-1].mean(0)).max()),
                    contact_accuracy=sum(r['contact_correct'] for r in selected)/sum(r['contact_total'] for r in selected),
                    horizon_s=selected[0]['horizon_s'])
    report = dict(protocol=dict(role='Previously studied validation mechanism diagnosis,not an untouched test',
        source_ids=[r['source_episode'] for r in sources], no_fitting=True, no_physical_trials=True,
        teacher_forcing_is_future_leakage_for_diagnostic_only=True, online_uses_teacher_forcing=False,
        hardware=False, PPO=False), metrics=metrics, records=records, whole_project_complete=False)
    (out / 'report.json').write_text(json.dumps(report, indent=2)+'\n')
    print(json.dumps(metrics, indent=2))


if __name__ == '__main__':
    main()
