"""Skill imagination with identity observed-state coordinates at every level."""
import numpy as np
import torch
from skill_macro_forecast import imagine as original_imagine


@torch.no_grad()
def imagine(b, model, cfg, artifact, device, obs, past, candidates):
    if model.num_levels == 1:
        return original_imagine(b, model, cfg, artifact, device, obs, past, candidates)
    count, horizon, dim = candidates.shape
    if dim != 15 or horizon % 4 or past.shape != (8, 15) or obs['proprio'].shape != (9, 35):
        raise ValueError('Invalid skill history or forecast horizon')
    actions = np.concatenate([np.broadcast_to(past, (count, 8, 15)), candidates], 1)
    batch = dict(pixels_level1=torch.as_tensor(obs['pixels'].copy()).permute(0, 3, 1, 2)[None],
                 proprio_level1=torch.as_tensor(obs['proprio'].copy())[None], action_level1=torch.as_tensor(actions.copy()))
    normalized = b.normalize(batch, artifact, device)
    jepa = model.get_level(1)
    z = jepa.encode(dict(pixels=normalized['pixels_level1'], proprio=normalized['proprio_level1']))['embed_0'].expand(count, -1, -1)
    action = jepa.action_embed(normalized['action_level1'])
    result = {}
    for level in range(1, model.num_levels + 1):
        jepa = model.get_level(level)
        if level > 1:
            if not model._level_uses_proprio(level):
                raise ValueError('All hierarchy levels must retain physical identity coordinates')
            z = jepa.encode(dict(pixels=z[:, ::2, :64], proprio_input=z[:, ::2, -35:]))['embed_0']
            chunks = action.reshape(count, action.shape[1] // 2, 2, action.shape[-1])
            action = jepa.action_embed(jepa.action_encoder(chunks))
        known, roll = z.shape[1], z
        history = int(cfg[f'level{level}'].wm.history_size)
        steps = min(horizon // 2**(level - 1), int(cfg[f'level{level}'].wm.rollout_n))
        for step in range(steps):
            end = known - 1 + step
            predicted = jepa.predict(roll[:, -history:], action[:, end-history+1:end+1])[:, -1:]
            roll = torch.cat([roll, predicted], 1)
        result[level] = roll[:, known:].cpu().numpy()
    return result


def states(prediction, artifact, decoders=None):
    from hjepa_geometry_cost import latent_proprio
    parts, times = [], []
    for level, z in sorted(prediction.items()):
        t = np.arange(1, z.shape[1] + 1) * .02 * 2**(level - 1)
        after = {1: 0., 2: .24, 3: .48}[level]
        keep = t > after + 1e-8
        parts.append(latent_proprio(z, artifact)[:, keep])
        times.append(t[keep])
    t = np.concatenate(times)
    if not np.all(np.diff(t) > 0):
        raise ValueError('Overlapping physical forecast ranges')
    return np.concatenate(parts, 1), t
