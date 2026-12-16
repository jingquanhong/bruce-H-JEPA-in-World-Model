"""Known controller configuration conditions the physical prediction head.

These are command-side settings available before execution, never outcomes,
shape labels, masses or hidden simulator parameters.
"""
import numpy as np
import torch
from torch import nn
from proprio_skill_blocks import ProprioSkillBlock
from skill_block_predictor import imagine as base_imagine

PROFILE_NAMES = ('terminal_polynomial', 'terminal_exponential', 'terminal_dcm',
                 'motion_aware_imu', 'final_capture_lateral_margin',
                 'diagonal_constrain_capture', 'diagonal_release_after_far',
                 'restore_unloaded_foot', 'wide_crossing_clearance',
                 'terminal_vertical_planned_hold', 'terminal_height_planned')


def profile(config):
    mode = config.get('terminal_controller', 'polynomial')
    if mode not in ('polynomial', 'exponential', 'dcm'):
        raise ValueError('Unknown terminal controller')
    return np.asarray([float(mode == name) for name in ('polynomial', 'exponential', 'dcm')] + [
        float(config.get('motion_aware_imu', False)),
        float(config.get('final_capture_lateral_margin', 0.)),
        float(config.get('diagonal_constrain_capture', False)),
        float(config.get('diagonal_release_after_far', False)),
        float(config.get('restore_unloaded_foot', False)),
        float(config.get('wide_crossing_clearance', config.get('clearance', .06))),
        float(config.get('terminal_vertical_mode', 'measured_stop') == 'planned_hold'),
        float(config.get('terminal_height_mode', 'measured') == 'planned')], dtype='f4')


class ControllerProfileBlock(ProprioSkillBlock):
    def __init__(self):
        super().__init__()
        self.input_dim += len(PROFILE_NAMES)
        self.net[0] = nn.Linear(self.input_dim, 256)
        self.input_mean = torch.zeros(self.input_dim)
        self.input_std = torch.ones(self.input_dim)
        self.profile = None

    def features(self, context, actions, macros, times):
        value = super().features(context, actions, macros, times)
        if self.profile is None or self.profile.shape != (len(context), len(PROFILE_NAMES)):
            raise ValueError('Explicit current controller profile required')
        return torch.cat([value, self.profile[:, None].expand(-1, value.shape[1], -1)], -1)


def load_blocks(path, device):
    data = torch.load(path, map_location='cpu', weights_only=False)
    if data.get('predictor_type') != 'known_controller_profile_readout':
        raise ValueError('Wrong controller-profile artifact')
    heads = {}
    for level, weights in data['heads'].items():
        head = ControllerProfileBlock().to(device)
        head.load_state_dict(weights, strict=True)
        heads[int(level)] = head.eval()
    return dict(heads=heads, checkpoint_sha256=data['parent_checkpoint_sha256'])


def imagine(b, model, cfg, artifact, device, obs, past, candidates, blocks, controller_profile):
    p = torch.as_tensor(np.asarray(controller_profile).copy(), device=device, dtype=torch.float32)
    if p.shape != (len(PROFILE_NAMES),):
        raise ValueError('Known controller profile schema changed')
    for head in blocks['heads'].values():
        head.profile = p[None].expand(len(candidates), -1)
    return base_imagine(b, model, cfg, artifact, device, obs, past, candidates, blocks)
