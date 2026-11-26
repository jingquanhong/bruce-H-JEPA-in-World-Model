#!/usr/bin/env python3
"""Export indexed episodes without relabelling failures or curriculum starts."""
import argparse
import hashlib
import json
import shutil
from pathlib import Path
import h5py
import numpy as np


def extract(run, row):
    pieces = []
    keys = ['qpos', 'qvel', 'next_qpos', 'next_qvel', 'action', 'target', 'torque',
            'torque_peak', 'motor_current_peak', 'reward', 'reward_components',
            'contact', 'foot_force', 'feet', 'foot_bounds', 'obstacle_contact',
            'terminated', 'truncated', 'success', 'outcome', 'root_control_force',
            'episode_id', 'episode_step', 'strength', 'friction_ratio']
    for file in sorted((run / 'traces').glob('*.h5')):
        with h5py.File(file) as h:
            start = int(h.attrs['global_step_start'])
            a, b = max(start, row['start']), min(start + len(h['qpos']), row['end'] + 1)
            if a < b:
                sl = slice(a - start, b - start)
                pieces.append({k: h[k][sl, row['env']] for k in keys})
    result = {k: np.concatenate([p[k] for p in pieces]) for k in keys}
    assert np.all(result['episode_id'] == row['episode_id'])
    result['state_time_s'] = np.arange(len(result['qpos']) + 1, dtype=np.float64) * .02
    result['complete_qpos'] = np.concatenate((result['qpos'], result['next_qpos'][-1:]))
    result['complete_qvel'] = np.concatenate((result['qvel'], result['next_qvel'][-1:]))
    return result


def main(a):
    run = a.run.resolve()
    cfg = json.loads((run / 'config.json').read_text())
    rows = [json.loads(l) for l in (run / 'episodes.jsonl').read_text().splitlines()]
    successes = [r for r in rows if r['outcome'] == 1]
    failures = [r for r in rows if r['outcome'] in (2, 3, 4)]
    # Every original failure already exists in lossless traces. NPZ export is
    # optional duplication for convenience; all successes are always exported.
    chosen = successes + (failures if a.all_failures else failures[:a.failures])
    out = a.out.resolve() if a.out else run / 'episode_exports'
    out.mkdir(parents=True, exist_ok=True)
    index_path = out / 'export_index.json'
    index = json.loads(index_path.read_text()) if index_path.exists() else []
    for row in chosen:
        if shutil.disk_usage(out).free < a.reserve_gb * 2**30:
            print('DISK_GUARD: original HDF5 traces remain available', flush=True)
            break
        kind = 'success' if row['outcome'] == 1 else 'failure'
        path = out / f'{kind}_{row["episode_id"]:07d}.npz'
        if path.exists():
            continue
        data = extract(run, row)
        meta = dict(row, config=cfg, control_dt_s=.02,
            torque_field='last of four 200Hz commands in each 50Hz action interval',
            motor_current_field='peak absolute current over that action interval',
            sensors='two simulated foot contacts; no fabricated four-switch measurements',
            provenance='physical rollout, ten leg torques only; no root control forces',
            independent_evaluation='evaluation.json if available; a stochastic screen alone is not policy qualification',
            hardware_qualified=False)
        np.savez_compressed(path, **data, metadata_json=json.dumps(meta))
        index.append(dict(file=str(path), sha256=hashlib.sha256(path.read_bytes()).hexdigest(), **row))
    (out / 'export_index.json').write_text(json.dumps(index, indent=2))
    print(json.dumps(dict(strict_screen_successes=len(successes),
                          original_failed_episodes=len(failures), npz_exports=len(index), out=str(out))))


if __name__ == '__main__':
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--run', type=Path, required=True)
    p.add_argument('--out', type=Path)
    p.add_argument('--failures', type=int, default=24)
    p.add_argument('--all-failures', action='store_true')
    p.add_argument('--reserve-gb', type=float, default=9.)
    main(p.parse_args())
