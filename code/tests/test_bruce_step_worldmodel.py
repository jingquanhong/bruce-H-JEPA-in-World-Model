"""Checks for frame invariance and unknown-action/failure censoring."""
import unittest
import numpy as np
import torch
from bruce_step_worldmodel import localize,target_indices,StepModel,StepRuntime,TIMES


class StepWorldModelTests(unittest.TestCase):
    def test_translation_invariant_local_physical_state(self):
        rng=np.random.default_rng(2);x=rng.normal(size=(9,40)).astype('f4')
        origin=np.array([.2,.3,.01],dtype='f4');shift=np.array([.8,-.4,.1],dtype='f4')
        translated=x.copy()
        for start in (25,31,34):translated[:,start:start+3]+=shift
        np.testing.assert_allclose(localize(x,origin),localize(translated,origin+shift),atol=3e-7)

    def test_unknown_next_action_censors_future(self):
        clocks=np.arange(0,6,.02)
        ids,mask=target_indices(clocks,2.7,4.3,np.array([.04,1.5,1.6,2.,3.2]))
        self.assertEqual(mask.tolist(),[True,True,False,False,False])
        self.assertTrue((clocks[ids[:2]]<=np.array([2.74,4.2])+1e-9).all())

    def test_failure_is_censored_not_padded(self):
        clocks=np.arange(0,3.02,.02)
        _,mask=target_indices(clocks,2.7,3.001,np.array([.04,.2,.4,.8]))
        self.assertEqual(mask.tolist(),[True,True,False,False])

    def test_matched_heads_have_same_parameter_count(self):
        model=StepModel()
        self.assertEqual(sum(p.numel() for p in model.heads['2'].parameters()),
                         sum(p.numel() for p in model.heads['3'].parameters()))
        for level,times in TIMES.items():
            out=model(dict(context=torch.zeros(3,9,40),latent=torch.zeros(3,9,64),action=torch.zeros(3,24)),level,torch.tensor(times))
            self.assertEqual(out.shape,(3,len(times),104))

    def test_score_penalizes_tracking_failure_and_instability(self):
        action=np.zeros((3,24),dtype='f4')
        fine=np.zeros((3,3,24,40),dtype='f4');coarse=np.zeros((3,3,20,40),dtype='f4')
        for x in (fine,coarse):x[...,39]=1.;x[...,23:25]=1.
        coarse[:,1,:,31:37]=.05
        coarse[:,2,:,39]=.9
        scores,_=StepRuntime.score({2:fine,3:coarse},action)
        self.assertLess(scores[0],scores[1]);self.assertLess(scores[0],scores[2])


if __name__=='__main__':unittest.main()
