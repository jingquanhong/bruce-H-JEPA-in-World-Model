"""Known pre-action macro forecasts + observed CAD/depth collision risk audit."""
import hashlib
import json
import sys
from pathlib import Path
from types import SimpleNamespace
import numpy as np

ROOT = Path(__file__).resolve().parents[1]
T = ROOT / 'output/bruce_hjepa_thesis_20261204'
sys.path[:0] = [str(ROOT / 'scripts'), str(ROOT / 'scripts/data/bruce')]
from observed_convex_body_geometry import ObservedConvexBodyGeometry
from depth_obstacle_map import DepthObstacleMap
from hjepa_geometry_cost import foot_bounds


def main():
    out = T / 'physical_body_collision_validation_v2'
    out.mkdir(exist_ok=False)
    body = ObservedConvexBodyGeometry()
    sources = json.loads((T / 'physical_hierarchy_worldmodels_v2/macro_sources.json').read_text())
    sources = [s for s in sources if s['split'] == 'val' and s['source_episode'] >= 206]
    predictions = []
    for model in ('hierarchy', 'flat'):
        for row in sources:
            path = T / f"physical_hierarchy_forecast_validation_v2/{model}_{row['source_episode']}.npz"
            with np.load(path) as f:
                keep = f['times'] <= .960001
                p, times = f['states'][keep], f['times'][keep]
            with np.load(Path(row['run']) / 'depth_observation.npz') as f:
                height_map = SimpleNamespace(height=f['height_map'].copy(), origin=f['origin'].copy(), resolution=float(f['resolution']))
            # Forecasts are already persisted from pre-action known history.
            risk = body.risk(p, height_map)
            bounds = foot_bounds(p)
            top = DepthObstacleMap.query_foot_bounds(height_map, bounds)
            feet = ((top > .008) & (bounds[..., 0, 2] < top + .003)).any(-1)
            links = {}
            for j, name in enumerate(risk['links']):
                flags = np.flatnonzero(risk['conservative_overlap'][:, j])
                if len(flags):
                    links[name] = float(times[flags[0]])
            predictions.append(dict(model=model, source_episode=row['source_episode'], run=row['run'], strategy=row['strategy'],
                forecast_sha256=hashlib.sha256(path.read_bytes()).hexdigest(), prediction_start_s=2.9, horizon_s=.96,
                body_risk=bool(links), body_risk_first_relative_s=links,
                foot_only_risk=bool(feet.any()), uses_future_observations=False, uses_actual_contact_labels=False))
    # Freeze all outputs before retrieving outcomes/diagnostics.
    (out / 'prelabel_predictions.json').write_text(json.dumps(predictions, indent=2) + '\n')
    rows = []
    for prediction in predictions:
        run = Path(prediction['run'])
        result = json.loads((run / 'result.json').read_text())
        with np.load(run / 'trace.npz') as f:
            physical = f['physics']
            index = np.flatnonzero(physical[:, 5])
            first = None if not len(index) else float(physical[index[0], 0])
        # Diagnostic flag is cumulative, so explicitly require its first event
        # within the trained forecast horizon, not a later failed outcome.
        collision_in_horizon = first is not None and 2.9 < first <= 3.860001
        rows.append(dict(prediction, actual_success=result['success'], actual_first_obstacle_contact_s=first,
            actual_contact_in_forecast_horizon=collision_in_horizon,
            actual_collision_links=result['metrics']['obstacle_collision_links']))
    metrics = {}
    for model in ('hierarchy', 'flat'):
        current = [r for r in rows if r['model'] == model]
        for field in ('body_risk', 'foot_only_risk'):
            metrics[model + '/' + field] = dict(
                true_positive=sum(r[field] and r['actual_contact_in_forecast_horizon'] for r in current),
                false_positive=sum(r[field] and not r['actual_contact_in_forecast_horizon'] for r in current),
                false_negative=sum(not r[field] and r['actual_contact_in_forecast_horizon'] for r in current),
                true_negative=sum(not r[field] and not r['actual_contact_in_forecast_horizon'] for r in current))
    report = dict(role='Post-hoc validation diagnostic of new whole-body geometry on saved causal physical-coordinate macro predictions',
        records=rows, metrics=metrics, model_weights_changed=False, planner_promoted=False,
        physical_trials=0, outcome_label_fitting=False, independent_noise_seeds=1,
        whole_project_complete=False, hardware=False, PPO=False,
        limitation='Tiny previously studied val set; geometric risk can false-alarm and prediction errors remain; no safety certificate')
    (out / 'report.json').write_text(json.dumps(report, indent=2) + '\n')
    print(json.dumps(dict(metrics=metrics, rows=[{k:r[k] for k in ('model','source_episode','strategy','body_risk','foot_only_risk','actual_contact_in_forecast_horizon')} for r in rows]), indent=2))


if __name__ == '__main__':
    main()
