"""Paired desktop latency, identical skill candidates and two-second horizon."""
import json
import sys
import time
from pathlib import Path
import numpy as np
import torch

ROOT = Path(__file__).resolve().parents[1]
T = ROOT / 'output/bruce_hjepa_thesis_20261204'
sys.path[:0] = [str(ROOT / 'scripts'), str(ROOT / 'scripts/data/bruce')]
import bruce_hjepa as b
from skill_macro_actions import encode
from skill_macro_forecast import imagine, states


def main():
    torch.set_num_threads(2)
    directory = T / 'macro_worldmodels_v1'
    rows = json.loads((directory / 'macro_sources.json').read_text())
    row = next(r for r in rows if r['split'] == 'val' and r['source_episode'] >= 206)
    # Load only saved causal history. No future observations or outcome labels.
    with np.load(T / 'macro_forecast_validation_v1' / f"hierarchy_{row['source_episode']}.npz") as f:
        obs = {k: f[k].copy() for k in ('pixels', 'proprio')}
        past = f['past'].copy()
    candidates = np.stack([encode(row['config'], skill, 2.9 + np.arange(100) * .02,
                                 row['decision_clock']) for skill in ('cross', 'bypass')])
    models = {}
    for name, level in [('hierarchy', 3), ('flat', 1)]:
        path = directory / name / f'l{level}_seed42/last.pt'
        model, cfg, artifact, device, _ = b.load_checkpoint(path)
        aux = torch.load(path.parent / 'landing_auxiliary.pt', map_location='cpu', weights_only=False)
        models[name] = (model, cfg, artifact, device, aux)
    def one(name):
        model, cfg, artifact, device, aux = models[name]
        torch.cuda.synchronize()
        begin = time.perf_counter()
        prediction = imagine(b, model, cfg, artifact, device, obs, past, candidates)
        physical, times = states(prediction, artifact, aux['state_decoders'])
        torch.cuda.synchronize()
        duration = time.perf_counter() - begin
        if not np.isfinite(physical).all() or abs(times[-1] - 2.) > 1e-8:
            raise ValueError('Benchmark must include finite full-horizon state readout')
        return duration
    for _ in range(3):
        for name in models:
            one(name)
    rounds = []
    for i in range(20):
        order = ['hierarchy', 'flat'] if i % 2 == 0 else ['flat', 'hierarchy']
        rounds.append({name: one(name) for name in order})
    metrics = {name: dict(median_s=float(np.median([r[name] for r in rounds])),
                          p95_s=float(np.quantile([r[name] for r in rounds], .95))) for name in models}
    report = dict(protocol=dict(paired_rounds=20, warmup_rounds=3, alternating_order=True,
                               horizon_s=2., candidate_count=2, input_dim=15,
                               includes='history encoder,trained-range imagination,CPU observed-state readout and transfer',
                               same_causal_history=True, same_macro_candidates=True, torch_threads=2,
                               hardware=torch.cuda.get_device_name(), future_observations_used=False,
                               hardware_qualification=False, desktop_only=True),
                  checkpoint_sha256={name: b.digest(directory / name / f'l{level}_seed42/last.pt')
                                     for name, level in [('hierarchy', 3), ('flat', 1)]},
                  metrics=metrics, rounds=rounds,
                  median_flat_over_hierarchy=metrics['flat']['median_s'] / metrics['hierarchy']['median_s'],
                  caveat='One desktop observation and two candidates; runtime benefit does not establish planning success orKhadas realtime capability')
    path = T / 'macro_forecast_validation_v1/paired_desktop_runtime.json'
    path.write_text(json.dumps(report, indent=2) + '\n')
    print(json.dumps(dict(metrics=metrics, median_flat_over_hierarchy=report['median_flat_over_hierarchy']), indent=2))


if __name__ == '__main__':
    main()
