"""JEPA latent trajectory blocks conditioned only on known skill actions.

Future encodings are training targets only. A block never consumes its own
previous prediction or a future sensor value. Physical identity coordinates
remain in the final35 latent dimensions.
"""
import numpy as np
import torch
from torch import nn


class SkillBlockPredictor(nn.Module):
    def __init__(self, history=3, embed_dim=99, action_dim=99, macro_dim=15, width=256):
        super().__init__()
        self.history = history
        self.input_dim = history*embed_dim + action_dim + macro_dim + 9
        self.net = nn.Sequential(nn.Linear(self.input_dim, width), nn.SiLU(),
            nn.Linear(width, width), nn.SiLU(), nn.Linear(width, embed_dim))
        self.register_buffer('input_mean', torch.zeros(self.input_dim))
        self.register_buffer('input_std', torch.ones(self.input_dim))

    def features(self, context, actions, macros, times):
        count, steps, _ = actions.shape
        if context.shape != (count, self.history, 99) or macros.shape != (count, steps, 15):
            raise ValueError('Incorrect historical/known-skill block schema')
        t = times.reshape(1, steps, 1).expand(count, -1, -1)
        phase = torch.cat([t] + [f(t*frequency) for frequency in (1., 2., 4., 8.) for f in (torch.sin, torch.cos)], -1)
        return torch.cat([context.flatten(1)[:, None].expand(-1, steps, -1), actions, macros, phase], -1)

    def forward(self, context, actions, macros, times):
        x = self.features(context, actions, macros, times)
        return context[:, -1:] + self.net((x-self.input_mean)/self.input_std)


def training_view(z, actions, raw_macros, level, steps):
    stride = 2**(level-1)
    known = 8//stride + 1
    if z.shape[1] < known+steps or raw_macros.shape[1] < 8+steps*stride:
        raise ValueError('Incomplete block targets; never pad a terminated episode')
    return dict(context=z[:, known-3:known], actions=actions[:, known-1:known-1+steps],
        macros=raw_macros[:, 8:8+steps*stride].reshape(-1, steps, stride, 15).mean(2),
        target=z[:, known:known+steps])


@torch.no_grad()
def imagine(b, model, cfg, artifact, device, obs, past, candidates, block_artifact):
    count, horizon, dim = candidates.shape
    if horizon != 100 or dim != 15 or past.shape != (8, 15) or obs['proprio'].shape != (9, 35):
        raise ValueError('Require9known states,8past skills and100known future skills')
    raw_actions = np.concatenate([np.broadcast_to(past, (count, 8, 15)), candidates], 1)
    batch = dict(pixels_level1=torch.as_tensor(obs['pixels'].copy()).permute(0, 3, 1, 2)[None],
        proprio_level1=torch.as_tensor(obs['proprio'].copy())[None], action_level1=torch.as_tensor(raw_actions.copy()))
    normalized = b.normalize(batch, artifact, device)
    first = model.get_level(1)
    z = first.encode(dict(pixels=normalized['pixels_level1'], proprio=normalized['proprio_level1']))['embed_0'].expand(count, -1, -1)
    action = first.action_embed(normalized['action_level1'])
    raw_tensor = torch.as_tensor(raw_actions, device=device, dtype=z.dtype)
    result = {}
    for level in range(1, model.num_levels+1):
        jepa = model.get_level(level)
        if level > 1:
            z = jepa.encode(dict(pixels=z[:, ::2, :64], proprio_input=z[:, ::2, -35:]))['embed_0']
            action = jepa.action_embed(jepa.action_encoder(action.reshape(count, action.shape[1]//2, 2, 99)))
        stride = 2**(level-1)
        steps = int(cfg[f'level{level}'].wm.rollout_n)
        known, history = z.shape[1], int(cfg[f'level{level}'].wm.history_size)
        if level in block_artifact['heads']:
            head = block_artifact['heads'][level]
            encoded_action = action[:, known-1:known-1+steps]
            macros = raw_tensor[:, 8:8+steps*stride].reshape(count, steps, stride, 15).mean(2)
            t = torch.arange(1, steps+1, device=device, dtype=z.dtype) * .02 * stride
            prediction = head(z[:, -history:], encoded_action, macros, t)
        else:
            roll = z
            for step in range(steps):
                end = known-1+step
                next_state = jepa.predict(roll[:, -history:], action[:, end-history+1:end+1])[:, -1:]
                roll = torch.cat([roll, next_state], 1)
            prediction = roll[:, known:]
        result[level] = prediction.cpu().numpy()
    return result


def load_blocks(path, device):
    data = torch.load(path, map_location='cpu', weights_only=False)
    heads = {}
    for level, weights in data['heads'].items():
        head = SkillBlockPredictor().to(device)
        head.load_state_dict(weights, strict=True)
        head.eval()
        heads[int(level)] = head
    return dict(heads=heads, checkpoint_sha256=data['parent_checkpoint_sha256'])
