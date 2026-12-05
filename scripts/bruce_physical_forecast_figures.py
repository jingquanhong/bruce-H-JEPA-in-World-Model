"""Export observed/predicted foot paths from already saved causal forecasts."""
import json
import sys
from pathlib import Path
import h5py
import numpy as np
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt

ROOT = Path(__file__).resolve().parents[1]
T = ROOT / 'output/bruce_hjepa_thesis_20261204'
sys.path[:0] = [str(ROOT / 'scripts'), str(ROOT / 'scripts/data/bruce')]
from hjepa_geometry_cost import foot_bounds


def main():
    out = T / 'physical_hierarchy_forecast_validation_v2'
    sources = json.loads((T / 'physical_hierarchy_worldmodels_v2/macro_sources.json').read_text())
    fig, axes = plt.subplots(2, 2, figsize=(10, 7), constrained_layout=True)
    exported = {}
    with h5py.File(T / 'physical_hierarchy_worldmodels_v2/data/bruce_val.h5') as data:
        for column, (source_id, height) in enumerate([(212, 4), (228, 6)]):
            source = next(r for r in sources if r['source_episode'] == source_id)
            paths = {}
            for model in ('hierarchy', 'flat'):
                with np.load(out / f'{model}_{source_id}.npz') as f:
                    keep = f['times'] <= .960001
                    paths[model] = foot_bounds(f['states'][keep]).mean(-2)
                    times = f['times'][keep]
            offset = int(data['ep_offset'][source['episode']]) + 145
            index = offset + np.rint(times/.02).astype(int)
            observed = foot_bounds(data['proprio'][index]).mean(-2)
            exported[f'source{source_id}_observed_feet'] = observed
            exported[f'source{source_id}_time'] = times
            for model in paths:
                exported[f'source{source_id}_{model}_feet'] = paths[model]
            for side, name in enumerate(('Right foot', 'Left foot')):
                ax = axes[side, column]
                ax.plot(observed[:, side, 0], observed[:, side, 2], 'k-o', ms=3, label='Recorded observed state')
                for model, label, color in [('hierarchy', 'H-JEPA identity hierarchy', '#347da8'), ('flat', 'Flat JEPA', '#d99b42')]:
                    points = paths[model][:, side]
                    ax.plot(points[:, 0], points[:, 2], '--o', ms=3, color=color, label=label)
                ax.set(xlabel='Foot center X (m)', ylabel='Foot center Z (m)', title=f'{height} cm development box / {name}')
                ax.grid(alpha=.25)
                if side == column == 0:
                    ax.legend(fontsize=8)
    fig.suptitle('Known skill forecasts at 2.9 s, next 0.96 s; previously studied validation\n2D foot paths do not certify whole-leg clearance or successful landing', fontsize=12)
    fig.savefig(out / 'interpretable_foot_forecasts.png', dpi=160)
    plt.close(fig)
    np.savez_compressed(out / 'interpretable_foot_forecasts.npz', **exported)
    print(str(out / 'interpretable_foot_forecasts.png'))


if __name__ == '__main__':
    main()
