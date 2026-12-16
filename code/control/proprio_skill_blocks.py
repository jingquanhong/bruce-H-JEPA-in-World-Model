"""Physical risk readout ablation: observed-state history, known skill only.

The visual JEPA encoders remain frozen, but their64 visual coordinates cannot
enter these physical predictors. This is a factorized dynamics baseline, not
evidence of a benefit from hierarchical visual representation learning.
"""
import torch
from skill_block_predictor import SkillBlockPredictor, imagine as block_imagine


class ProprioSkillBlock(SkillBlockPredictor):
    def features(self, context, actions, macros, times):
        physical = context.clone()
        physical[..., :64] = 0.
        return super().features(physical, actions, macros, times)


def load_blocks(path, device):
    data = torch.load(path, map_location='cpu', weights_only=False)
    if data.get('predictor_type') != 'proprio_history_physical_readout':
        raise ValueError('Wrong physical readout artifact')
    heads = {}
    for level, weights in data['heads'].items():
        head = ProprioSkillBlock().to(device)
        head.load_state_dict(weights, strict=True)
        heads[int(level)] = head.eval()
    return dict(heads=heads, checkpoint_sha256=data['parent_checkpoint_sha256'])


imagine = block_imagine
