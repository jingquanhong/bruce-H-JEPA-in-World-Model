"""Check physical coordinates survive both temporal hierarchy encoders."""
import sys
import unittest
from pathlib import Path
import torch
ROOT = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(ROOT / 'scripts'), str(ROOT / 'scripts/data/bruce')]
import bruce_hjepa as b
from bruce_physical_hierarchy import physical_config


class PhysicalHierarchyChecks(unittest.TestCase):
    def test_all_hierarchy_levels_preserve_observed_coordinates_at_exact_times(self):
        torch.set_num_threads(2)
        cfg = physical_config(b.config, 3)
        model, _ = b.create_world_model(cfg)
        model.eval()
        proprio = torch.arange(9*35, dtype=torch.float32).reshape(1, 9, 35)/100
        batch = dict(pixels_level1=torch.zeros(1, 9, 3, 64, 64), proprio_level1=proprio,
                     action_level1=torch.zeros(1, 9, 15))
        with torch.no_grad():
            encoded = model.encode_hierarchical(batch, sparse_level1_encode=False)
        for level in range(1, 4):
            self.assertTrue(model._level_uses_proprio(level))
            torch.testing.assert_close(encoded[f'embed_{level}'][..., -35:], proprio[:, ::2**(level-1)], rtol=0., atol=0.)


if __name__ == '__main__':
    unittest.main()
