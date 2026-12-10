import unittest
import numpy as np
from bruce_offline_motor_dataset import causal_indices,recent_source_updates,segments


class AlignmentTests(unittest.TestCase):
    def test_never_uses_future_or_spans_missing_commands(self):
        ids,valid=causal_indices([1.,1.01,1.1],np.array([.99,1.,1.009,1.04,1.1]),.02)
        np.testing.assert_array_equal(ids,[0,0,0,1,2])
        np.testing.assert_array_equal(valid,[False,True,True,False,True])

    def test_stale_shared_memory_is_excluded(self):
        rows=np.array([[0.,100.],[.01,100.],[.02,100.01],[.04,100.01],[.05,100.01]])
        np.testing.assert_array_equal(recent_source_updates(rows,1),[False,False,True,True,False])

    def test_windows_cannot_cross_a_gap(self):
        self.assertEqual(segments(np.array([0,1,1,0,1,1,1],bool),minimum=2),[(1,3),(4,7)])

    def test_clock_reset_rejected(self):
        with self.assertRaises(ValueError):causal_indices([1.,.9],np.array([1.]),.02)


if __name__=='__main__':unittest.main()
