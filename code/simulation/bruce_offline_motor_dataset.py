"""Causal, session-isolated local motor/sensor corpus. Never accesses hardware.

Native DH sensor coordinates and BEAR motor request coordinates are retained:
they are identical in the archived hardware worker and simulation trace writer.
Requests are NOT represented as measured actuator output. Unknown-support data
is explicitly conditioned and is ineligible for autonomous balance evaluation.
"""

from tools.project_paths import relocate as relocate_recorded_paths
import argparse, hashlib, json
from pathlib import Path
import h5py
import numpy as np

ROOT = Path(__file__).resolve().parents[1]
T = ROOT.parent/'results/experiments/bruce_hjepa_thesis_20261204'
DT = .02
NAMES = ([f'q_DH_{i}_rad' for i in range(10)] +
         [f'dq_DH_{i}_rad_s' for i in range(10)] +
         [f'gyro_{a}_rad_s' for a in 'xyz'] +
         [f'accel_{a}_m_s2' for a in 'xyz'] +
         [f'contact_switch_{i}' for i in range(4)])


def sha(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def causal_indices(t, grid, maximum_age):
    """Zero-order hold from the past only; no interpolation across a gap."""
    t = np.asarray(t)
    if len(t) == 0 or np.any(np.diff(t) <= 0):
        raise ValueError('Strictly increasing nonempty source clock required')
    ids = np.searchsorted(t, grid, side='right') - 1
    valid = ids >= 0
    ids = np.maximum(ids, 0)
    age = grid-t[ids]
    return ids, valid & (age >= -1e-10) & (age <= maximum_age)


def recent_source_updates(rows, column, maximum_age=.02):
    """Evidence of a recent source update, not a claim of absolute sensor age.

    Sensor clocks are wall time; the logger clock is monotonic. We never
    subtract those clocks or infer an unrecorded wall-to-monotonic offset.
    """
    changed = np.r_[False, np.diff(rows[:, column]) > 0]
    most_recent = np.maximum.accumulate(np.where(changed, rows[:, 0], -np.inf))
    return rows[:, 0]-most_recent <= maximum_age


def segments(valid, minimum=25):
    changes = np.diff(np.r_[False, valid, False].astype(int))
    return [(int(a), int(b)) for a, b in zip(np.where(changes == 1)[0],
            np.where(changes == -1)[0]) if b-a >= minimum]


def export(out):
    out.mkdir(exist_ok=False)
    sources = relocate_recorded_paths(json.loads((T/'coverage_skill_worldmodels_v1/macro_sources.json').read_text()))
    sources = [dict(r, domain='sim', session=Path(r['run']).name,
                    group='sim_noise_'+str(r['config']['seed'])) for r in sources]
    for p in sorted((ROOT.parent/'results/experiments').glob('**/actual-motor-commands.jsonl')):
        if 'source_snapshot' in str(p) or not (p.parent/'raw-sensors.npz').exists():
            continue
        if not p.stat().st_size:
            continue
        # A whole acquisition date is reserved, preventing adjacent reattempts
        # from crossing splits. All modalities/windows of each session stay put.
        session = p.parent.name
        if not session.startswith('step-'):
            continue  # passive board validation is not a motor experiment
        day = session.split('-')[1]
        sources.append(dict(domain='real', run=str(p.parent), session=session,
            group='hardware_day_'+day, split='val' if day == '20261129' else 'train'))
    episodes, audits = [], []
    with h5py.File(out/'motor_sensor.h5', 'x') as f:
        f.attrs.update(schema_version=1, dt_s=DT, state_names=json.dumps(NAMES),
            action_semantics='BEAR requested torque_Nm[10],position_rad[10],velocity_rad_s[10];not measured output',
            state_frame='native DH right leg then left leg; body-frame raw IMU; four physical switches',
            timestamps='causal past-only ZOH, no terminal padding, no cross-gap windows')
        for source in sources:
            run = Path(source['run']); domain = source['domain']
            if domain == 'sim':
                path = run/'trace.npz'
                with np.load(path) as trace:
                    raw = trace['sensor_packets']; motor = trace['motor_request']
                    if raw.shape != (len(motor), 31):
                        raise ValueError('Simulation sensor/request schema mismatch')
                    st, states, at, actions = raw[:, 0], raw[:, 1:], raw[:, 0], motor
                freshness = np.ones(len(st), bool)
                support = 'free_simulation'; mode = 0
                hashes = {str(path): sha(path)}
            else:
                path, commands = run/'raw-sensors.npz', run/'actual-motor-commands.jsonl'
                raw = np.load(path)['packets']
                if raw.ndim != 2 or raw.shape[1] != 33:
                    raise ValueError('Hardware logger schema mismatch')
                records = [json.loads(s) for s in commands.read_text().splitlines()]
                records = [r for r in records if len(r.get('raw_motor_request', [])) == 30]
                st, states = raw[:, 0], raw[:, 3:]
                at = np.array([r['monotonic'] for r in records])
                actions = np.array([r['raw_motor_request'] for r in records])
                # Do not treat stale repeated shared-memory values as fresh.
                freshness = recent_source_updates(raw, 1) & recent_source_updates(raw, 2)
                support, mode = 'unknown_support_local_dynamics_only', 1
                hashes = {str(path): sha(path), str(commands): sha(commands)}
            if not len(at):
                continue
            grid = np.arange(np.ceil(max(st[0], at[0])/DT),
                             np.floor(min(st[-1], at[-1])/DT)+1)*DT
            si, sv = causal_indices(st, grid, .010)
            ai, av = causal_indices(at, grid, .020)
            valid = sv & av & freshness[si] & np.isfinite(states[si]).all(1) & np.isfinite(actions[ai]).all(1)
            support_codes = np.full(len(grid), mode, np.uint8)
            if domain == 'real' and (run/'operator-observation.json').exists():
                observation = relocate_recorded_paths(json.loads((run/'operator-observation.json').read_text()))
                reset = relocate_recorded_paths(json.loads((run/'ground-reset.json').read_text())) if (run/'ground-reset.json').exists() else {}
                if observation.get('support') == 'fall_arrest_only_operator_report' and 'monotonic' in reset:
                    support_codes[grid >= reset['monotonic']] = 2
                    support = 'unknown_before_ground_then_operator_reported_fall_arrest_only'
                hashes[str(run/'operator-observation.json')] = sha(run/'operator-observation.json')
            parts = segments(valid)
            for start, end in parts:
                ep = len(episodes); g = f.create_group(f'episodes/{ep:04d}')
                for key, values in [('state', states[si[start:end]].astype('f4')),
                                    ('request', actions[ai[start:end]].astype('f4')),
                                    ('timestamp', grid[start:end]),
                                    ('state_age_s', grid[start:end]-st[si[start:end]]),
                                    ('request_age_s', grid[start:end]-at[ai[start:end]]),
                                    ('support_code', support_codes[start:end])]:
                    g.create_dataset(key, data=values, compression='gzip')
                record = dict(index=ep, frames=end-start, source=str(run), domain=domain,
                    session=source['session'], group=source['group'], split=source['split'],
                    support=support, source_start_s=float(grid[start]), source_end_s=float(grid[end-1]),
                    autonomous_success_label=None, balance_risk_training_eligible=domain == 'sim',
                    camera_present=False, minimum_windows_per_segment=1)
                g.attrs['metadata'] = json.dumps(record)
                episodes.append(record)
            audits.append(dict(source=str(run), domain=domain, split=source['split'],
                raw_sensor_rows=len(st), logged_requests=len(at), grid_frames=len(grid),
                accepted_frames=sum(b-a for a,b in parts), segments=len(parts), source_sha256=hashes,
                real_absolute_sensor_age_known=False if domain=='real' else True,
                hardware_source_recent_update_bound_s=.02 if domain=='real' else None))
    train_groups = {e['group'] for e in episodes if e['split']=='train'}
    val_groups = {e['group'] for e in episodes if e['split']=='val'}
    if train_groups & val_groups:
        raise ValueError('Session group leakage')
    counts = {f'{domain}_{split}':dict(segments=sum(e['domain']==domain and e['split']==split for e in episodes),
        frames=sum(e['frames'] for e in episodes if e['domain']==domain and e['split']==split),
        sessions=len({e['session'] for e in episodes if e['domain']==domain and e['split']==split}))
        for domain in ('sim','real') for split in ('train','val')}
    card = dict(episodes=episodes, counts=counts, audit=audits, data_sha256=sha(out/'motor_sensor.h5'),
        source_code_sha256=sha(Path(__file__)), session_groups_disjoint=True, outcome_labels_used=False,
        heldout_shape_or_evaluation_data_used=False, new_hardware=False, PPO=False,
        support_codes={'0':'free simulation','1':'unknown hardware support: separately conditioned local dynamics only',
                       '2':'operator-reported fall-arrest only after ground reset'},
        limitations=['Hardware source freshness is evidenced by recent source clock changes, not absolute timestamp age.',
            'Actual requests were logged; motor output, external support forces and camera extrinsics are not inferred.',
            'This corpus supports sensor/motor system identification, not a hardware crossing success claim.'])
    (out/'dataset_card.json').write_text(json.dumps(card, indent=2, ensure_ascii=False)+'\n')
    print(json.dumps(counts), flush=True)
    return card


if __name__ == '__main__':
    p=argparse.ArgumentParser(description=__doc__);p.add_argument('--out',type=Path,required=True)
    export(p.parse_args().out.resolve())
