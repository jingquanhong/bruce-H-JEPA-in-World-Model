"""Physical invariants of motor transmission and conservative command limits."""
import torch
from koala_actuator import KoalaActuator, PROFILE


def main():
    torch.manual_seed(71)
    q=torch.zeros((12,10))
    m=KoalaActuator(12,'cpu',q,torch.full((10,),-2.5),torch.full((10,),2.5))
    dq=torch.randn_like(q)
    tau=torch.randn_like(q)
    # Transmission must preserve virtual work, including differential hips.
    assert torch.allclose((tau*dq).sum(-1), ((tau@m.bj)*(dq@m.jb.T)).sum(-1),atol=1e-5)
    dt=.02;last=m.reference_velocity.clone();max_acc=0.;max_speed=0.
    for i in range(1800):
        desired=.3*torch.sin(torch.tensor(i*dt*.7))*torch.ones_like(q)
        m.govern_reference(desired,dt)
        max_speed=max(max_speed,float(m.reference_velocity.abs().max()))
        max_acc=max(max_acc,float(((m.reference_velocity-last)/dt).abs().max()))
        last=m.reference_velocity.clone()
    assert max_speed <= 4.001
    assert max_acc <= 5.01, max_acc
    # High forward speed must reduce drive torque, not preserve stall torque.
    m.reset(torch.arange(12),q,False)
    fast_motor=torch.full_like(q,30.)
    fast_joint=fast_motor@m.bj.T
    for _ in range(20):
        applied,speed,motor,limit=m.apply(torch.full_like(q,100.),fast_joint,.005)
        assert bool((motor.abs() <= limit+1e-5).all())
        assert float((applied@m.bj-motor).abs().max()) < 1e-5
        assert float(applied.abs().max()) <= 10.501
    # Burst use is bounded even at zero speed; no perpetual peak torque.
    m.reset(torch.arange(12),q,False)
    for _ in range(500):m.apply(torch.full_like(q,10.),torch.zeros_like(q),.005)
    assert float(m.dose.max()) <= PROFILE['squared_torque_budget_Nm2_s']+.002
    assert bool(m.guard(q,torch.full_like(q,50.)).all())
    # Randomization must preserve an identified faster current-loop range.
    # Previously it silently replaced any selected response by 10 ms.
    for response in (.00025,.002,.010):
        n=KoalaActuator(12,'cpu',q,torch.full((10,),-2.5),torch.full((10,),2.5))
        n.response_time_s=response
        perturbation=n.configure_perturbations(71,1.)
        assert float(n.response_time_s.min())>=response*.8-1e-9
        assert float(n.response_time_s.max())<=response*1.2+1e-9
        assert abs(perturbation['response_time_range_s'][1]-response*1.2)<1e-12
    print({'passed':True,'checks':['transmission_virtual_work','reference_speed_and_acceleration',
           'speed_dependent_drive_torque','burst_budget','overspeed_guard'],
           'reference_max_speed':max_speed,'reference_max_acceleration':max_acc})


if __name__=='__main__':main()
