"""Check sensor timing, reproducibility, and motor perturbation envelopes offline."""
import numpy as np
import torch
from crossing_robustness import FeedbackNoise
from koala_actuator import KoalaActuator


def sample(q=0.):
    return dict(base_pos=np.zeros(3),base_quat=np.array([1.,0.,0.,0.]),
        base_vel=np.zeros(3),base_ang=np.zeros(3),dof_pos=np.r_[np.zeros(6),np.full(10,q)],
        dof_vel=np.zeros(16),contact=np.ones(2,dtype=bool))


def main():
    delayed=FeedbackNoise(7,0.,1)
    first=delayed.apply(sample(.1));second=delayed.apply(sample(.2))
    assert np.allclose(first['dof_pos'][6:],.1)
    assert np.allclose(second['dof_pos'][6:],.1)
    assert np.allclose(delayed.local_encoders[0],.2)
    left=FeedbackNoise(91,1.,1);right=FeedbackNoise(91,1.,1)
    for k in range(100):
        original=sample(.01*k);a=left.apply(original);b=right.apply(sample(.01*k))
        assert all(np.array_equal(a[key],b[key]) for key in a)
        assert abs(np.linalg.norm(a['base_quat'])-1)<1e-12
        assert np.allclose(original['dof_pos'][6:],.01*k)
    q=torch.zeros((1,10));lower=torch.full((10,),-2.);upper=-lower
    motor=KoalaActuator(1,'cpu',q,lower,upper)
    motor.configure_perturbations(41,1.)
    for k in range(500):
        speed=torch.full((1,10),5. if k%2 else -5.)
        tau,vm,tm,cap=motor.apply(torch.full((1,10),20.),speed,.005)
        assert torch.isfinite(tau).all()
        assert (tm.abs()<=cap+1e-6).all()
        assert tau.abs().max()<=10.5+1e-5
    print(dict(passed=True,checks=['host_delay_and_independent_noisy_local_encoder',
        'seed_reproducibility','normalized_attitude','input_not_mutated','perturbed_motor_envelope']))


if __name__=='__main__':main()
