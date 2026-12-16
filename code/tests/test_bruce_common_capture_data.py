"""Audit the descriptor alias and causal boundaries against actual old traces."""

from tools.project_paths import relocate as relocate_recorded_paths
import json
from pathlib import Path
import unittest
import numpy as np
import bruce_common_capture_skill_data as data

P = Path(__file__).resolve().parents[2] / 'results/experiments/bruce_hjepa_finish_20261206'


class CommonCaptureDataTests(unittest.TestCase):
    def test_descriptor_adapter_copies_raw_and_preserves_other_fields(self):
        raw = np.zeros((3, 24), dtype=np.float32)
        raw[:, 22] = 8; raw[:, 15] = 1; raw[:, 7] = 1; raw[:, 13] = .02
        original = raw.copy()
        adapted = data.normalize_actions(raw, {}, {'cross_forward_capture_margin': 0.})
        np.testing.assert_array_equal(raw, original)
        self.assertTrue((adapted[:, 22] == 9).all())
        self.assertTrue((adapted[:, 13] == 0.).all())
        indices = [i for i in range(24) if i not in (13, 22)]
        np.testing.assert_array_equal(adapted[:, indices], original[:, indices])

    def test_actual_development_contracts_preserve_unknown_boundaries(self):
        for relative in ['posture_transition_development_v1/cross12_s90701',
                         'lateral_capture_development_v2/bypass_s90701']:
            run = P / relative
            result = relocate_recorded_paths(json.loads((run / 'result.json').read_text()))
            arguments = relocate_recorded_paths(json.loads((run / 'arguments.json').read_text()))
            events = [json.loads(line) for line in (run / 'step_decisions.jsonl').read_text().splitlines()]
            actions = [data.normalize_actions(np.load(run / f'step_decision_{i:03d}.npz')['actions'], e,
                arguments)[e['selected']] for i, e in enumerate(events)]
            boundaries = data.semantic_boundaries(events, actions, result)
            self.assertTrue(boundaries[0])
            self.assertFalse(boundaries[-1])
            self.assertTrue(all(boundaries[i] for i, e in enumerate(events) if e['kind'] == 'lateral'))
            events[-1]['method'] = 'hierarchy'
            with self.assertRaises(ValueError): data.semantic_boundaries(events, actions, result)


if __name__ == '__main__': unittest.main()
