"""Post-hoc depth/observed-state whole-body risk diagnostic, no new physics."""
import hashlib
import json
import sys
import time
from pathlib import Path
from types import SimpleNamespace
import numpy as np

ROOT = Path(__file__).resolve().parents[1]
T = ROOT / 'output/bruce_hjepa_thesis_20261204'
sys.path[:0] = [str(ROOT / 'scripts'), str(ROOT / 'scripts/data/bruce')]
from observed_convex_body_geometry import ObservedConvexBodyGeometry as ObservedBodyGeometry
from hjepa_geometry_cost import foot_bounds
from depth_obstacle_map import DepthObstacleMap


def main():
    out = T / 'observed_convex_body_collision_diagnostic_v1'
    out.mkdir(exist_ok=True)
    if any(out.iterdir()):
        raise FileExistsError('Preserve completed or partial diagnostic evidence')
    body = ObservedBodyGeometry()
    rows = []
    for height in (4, 6):
        run = T / f'crossing_clearance_development_v1/box_h{height:02d}_s27004'
        with np.load(run / 'depth_observation.npz') as f:
            observation = SimpleNamespace(height=f['height_map'].copy(), origin=f['origin'].copy(), resolution=float(f['resolution']))
        with np.load(run / 'trace.npz') as f:
            # The actual causal observed35; not qpos or truth_robot_state.
            p = np.c_[f['controller_proprio'][::10], f['state'][::10, 3:6]]
            times = f['state'][::10, 0].copy()
        begin = time.perf_counter()
        risk = body.risk(p, observation)
        elapsed = time.perf_counter() - begin
        bounds = foot_bounds(p)
        occupied = DepthObstacleMap.query_foot_bounds(observation, bounds)
        feet = ((occupied > .008) & (bounds[..., 0, 2] < occupied + .003)).any(1)
        np.savez_compressed(out / f'box_h{height:02d}.npz', observed_proprio=p, times=times,
            body_overlap=risk['conservative_overlap'], body_penetration=risk['penetration_upper_bound_m'], foot_overlap=feet)
        # Contact outcomes and true physics are read only after risk output saved.
        result = json.loads((run / 'result.json').read_text())
        with np.load(run / 'trace.npz') as f:
            contact = f['physics'][:, 5].astype(bool)
            first = np.flatnonzero(contact)
            actual_contact_s = None if not len(first) else float(f['physics'][first[0], 0])
        flagged = {}
        for i, name in enumerate(risk['links']):
            index = np.flatnonzero(risk['conservative_overlap'][:, i])
            if len(index):
                flagged[name] = dict(first_s=float(times[index[0]]), flagged_samples=int(len(index)),
                                     max_penetration_bound_m=float(risk['penetration_upper_bound_m'][:, i].max()))
        row = dict(height_cm=height, run=str(run), actual_success=result['success'],
            actual_obstacle_contact=result['metrics']['obstacle_contact'], actual_contact_links=result['metrics']['obstacle_collision_links'],
            actual_first_contact_s=actual_contact_s, observed_body_risk_links=flagged,
            foot_only_flagged_samples=int(feet.sum()), samples=len(p), body_risk_wall_s=elapsed,
            body_risk_ms_per_state=1000 * elapsed / len(p),
            input='Stored causal joint/IMU/rolling estimate and recorded pre-motion depth map only',
            diagnostic_time='Contemporaneous observed state, NOT prediction before the motion',
            conservative_box_flags_are_contacts=False)
        rows.append(row)
    report = dict(role='Post-hoc mechanism diagnostic on two already inspected development cases', records=rows,
                  source_sha256={str(p): hashlib.sha256(p.read_bytes()).hexdigest() for p in [Path(__file__), ROOT / 'scripts/data/bruce/observed_convex_body_geometry.py', ROOT / 'scripts/data/bruce/observed_body_geometry.py']},
                  whole_project_complete=False, model_fitted=False, physical_trials=0, hardware=False, PPO=False,
                  uncertainty='CAD convex bounds, depth dilation and estimator error can produce false positives; no contact or safety certificate')
    (out / 'report.json').write_text(json.dumps(report, indent=2) + '\n')
    print(json.dumps(report, indent=2))


if __name__ == '__main__':
    main()
