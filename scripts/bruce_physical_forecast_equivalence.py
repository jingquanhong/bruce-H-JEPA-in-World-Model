"""Check optimized physical skill forecasts against joint hierarchical encoding."""
import json
import sys
from pathlib import Path
import numpy as np
import torch

ROOT = Path(__file__).resolve().parents[1]
T = ROOT / 'output/bruce_hjepa_thesis_20261204'
sys.path[:0] = [str(ROOT / 'scripts'), str(ROOT / 'scripts/data/bruce')]
import bruce_hjepa as b
from physical_skill_forecast import imagine


def main():
    torch.set_num_threads(2)
    path = T / 'physical_hierarchy_worldmodels_v2/hierarchy/l3_seed42/last.pt'
    model, cfg, artifact, device, _ = b.load_checkpoint(path)
    audit = T / 'physical_hierarchy_forecast_validation_v2'
    example = sorted(audit.glob('hierarchy_*.npz'))[0]
    with np.load(example) as f:
        obs = {k: f[k].copy() for k in ('pixels', 'proprio')}
        past, candidates = f['past'].copy(), f['candidates'].copy()
    optimized = imagine(b, model, cfg, artifact, device, obs, past, candidates)
    # The joint encoder receives repeated KNOWN final observations as unused
    # placeholders. Temporal window1 encodes each state independently; only
    # the9/5/3 historical states enter the reference rollout. No true future
    # observations are present. The extra last action is also unused.
    padded = {k: np.concatenate([v, np.repeat(v[-1:], 100, axis=0)]) for k, v in obs.items()}
    actions = np.concatenate([past, candidates[0], candidates[0, -1:]], 0)
    batch = dict(pixels_level1=torch.as_tensor(padded['pixels']).permute(0, 3, 1, 2)[None],
                 proprio_level1=torch.as_tensor(padded['proprio'])[None], action_level1=torch.as_tensor(actions)[None])
    batch = b.normalize(batch, artifact, device)
    lengths = [model.get_level(k).target_length for k in range(1, 4)]
    try:
        for k in range(1, 4):
            model.get_level(k).target_length = None
        with torch.no_grad():
            encoded = model.encode_hierarchical(batch, sparse_level1_encode=False)
    finally:
        for k, length in enumerate(lengths, 1):
            model.get_level(k).target_length = length
    error = {}
    with torch.no_grad():
        for level in range(1, 4):
            known = {1: 9, 2: 5, 3: 3}[level]
            history = int(cfg[f'level{level}'].wm.history_size)
            roll = encoded[f'embed_{level}'][:, :known]
            action = encoded[f'action_{level}']
            for step in range(optimized[level].shape[1]):
                end = known - 1 + step
                predicted = model.get_level(level).predict(roll[:, -history:], action[:, end-history+1:end+1])[:, -1:]
                roll = torch.cat([roll, predicted], 1)
            error[level] = float(np.max(abs(roll[:, known:].cpu().numpy() - optimized[level])))
    report = dict(max_abs_error=error, tolerance=5e-5, passed=max(error.values()) < 5e-5,
        reference='Joint encode_hierarchical+independent per-level rollout; future observation placeholders repeat known final state and are never used',
        future_truth_used=False, checkpoint_sha256=b.digest(path))
    (audit / 'implementation_equivalence.json').write_text(json.dumps(report, indent=2)+'\n')
    print(json.dumps(report, indent=2))
    if not report['passed']:
        raise ValueError('Optimized physical forecast differs from joint encoder rollout')


if __name__ == '__main__':
    main()
