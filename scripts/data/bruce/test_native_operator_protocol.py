import json,tempfile,unittest
from pathlib import Path
from native_operator_protocol import request_ground,request_cross


class OperatorProtocolChecks(unittest.TestCase):
    def test_ground_never_requests_a_step_and_requires_weight_bearing_confirmation(self):
        with tempfile.TemporaryDirectory() as d:
            f=Path(d);state={'phase':'await_ground'}
            with self.assertRaises(RuntimeError):request_ground(f,state,False,now=10.)
            self.assertFalse((f/'operator-ready').exists())
            request_ground(f,state,True,now=10.)
            self.assertTrue((f/'operator-ready').exists())
            self.assertFalse((f/'cross-once').exists())
            self.assertFalse((f/'prepare-crossing').exists())

    def test_cross_requires_fresh_stable_balance_and_is_once_per_session(self):
        with tempfile.TemporaryDirectory() as d:
            f=Path(d);state={'phase':'balanced_ready'}
            with self.assertRaises(RuntimeError):request_cross(f,state,True,now=10.)
            (f/'crossing-state.json').write_text(json.dumps({'stage':'balanced_ready','stable_before':True,'monotonic':10.}))
            with self.assertRaises(RuntimeError):request_cross(f,state,False,now=10.01)
            with self.assertRaises(RuntimeError):request_cross(f,state,True,now=11.)
            request_cross(f,state,True,now=10.01)
            self.assertTrue((f/'prepare-crossing').exists());self.assertTrue((f/'cross-once').exists())
            with self.assertRaises(RuntimeError):request_cross(f,state,True,now=10.02)


if __name__=='__main__':unittest.main()
