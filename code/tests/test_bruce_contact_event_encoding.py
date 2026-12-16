import unittest
from unittest.mock import patch
import numpy as np
import bruce_step_worldmodel as worldmodel
from bruce_contact_event_encoding import shared_encoding_scope


class Frozen:
    training = False

    def parameters(self):
        return []


class EncodingTests(unittest.TestCase):
    def test_same_inputs_share_but_new_scope_recomputes(self):
        parent, artifact = Frozen(), {}
        pixels, proprio = np.zeros((9,3,3,3)), np.zeros((9,35))
        with patch.object(worldmodel,'encode',return_value={'z':1}) as call:
            with shared_encoding_scope() as count:
                a = worldmodel.encode(parent,artifact,'cpu',pixels,proprio,'hierarchy')
                b = worldmodel.encode(parent,artifact,'cpu',pixels,proprio,'hierarchy')
                self.assertIs(a,b)
                self.assertEqual(count,dict(requests=2,executions=1,hits=1))
            with shared_encoding_scope():
                worldmodel.encode(parent,artifact,'cpu',pixels,proprio,'hierarchy')
            self.assertEqual(call.call_count,2)

    def test_changed_observation_and_trainable_model_are_not_reused(self):
        parent, artifact = Frozen(), {}
        x, p = np.zeros((9,3,3,3)), np.zeros((9,35))
        with patch.object(worldmodel,'encode',return_value={'z':1}) as call:
            with shared_encoding_scope() as count:
                worldmodel.encode(parent,artifact,'cpu',x,p,'hierarchy')
                p[0,0] = 1
                worldmodel.encode(parent,artifact,'cpu',x,p,'hierarchy')
                parent.training = True
                worldmodel.encode(parent,artifact,'cpu',x,p,'hierarchy')
                self.assertEqual(count['hits'],0)
            self.assertEqual(call.call_count,3)

    def test_exception_restores_original_encoder(self):
        original = worldmodel.encode
        with self.assertRaises(ValueError):
            with shared_encoding_scope():
                raise ValueError('test')
        self.assertIs(worldmodel.encode,original)


if __name__ == '__main__':
    unittest.main()
