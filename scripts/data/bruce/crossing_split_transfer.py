"""Advance the body during double support, keeping fore-aft COM over stance.

Lateral LIP preview is retained. Only fore-aft task references are changed;
the physical motor controller and simulator dynamics remain responsible for
tracking them. This does not assert that scheduled contacts actually occurred.
"""
import numpy as np
from measured_crossing_plan import transition
from model_based_crossing import CaptureLanding


class SplitForwardTransfer:
    def __init__(self, plan, swing_fraction=0.):
        self.plan=plan
        self.fraction=swing_fraction
        first=plan.sample(plan.ends[1]-1e-7)
        self.transfer_poly=CaptureLanding.polynomial(
            plan.com0[0]+swing_fraction*(first[1][0]-plan.com0[0]),
            swing_fraction*first[2][0],swing_fraction*first[3][0],
            plan.feet1[1,0]+.005,plan.ends[2]-plan.ends[1])

    def sample(self,t,reference):
        phase,c,cv,ca,feet,fv,fa,stance=reference
        c=c.copy();cv=cv.copy();ca=ca.copy()
        p=self.plan
        initial=p.com0[0]
        support=p.feet1[1,0]+.005
        final=np.mean(p.feet2[:,0])+p.settle_forward_bias
        if t<p.ends[1]:
            x,v,a=initial+self.fraction*(c[0]-initial),self.fraction*cv[0],self.fraction*ca[0]
        elif t<p.ends[2]:
            x,v,a=CaptureLanding.evaluate(self.transfer_poly,t-p.ends[1],p.ends[2]-p.ends[1])
        elif t<p.ends[3]:
            x,v,a=support,0.,0.
        else:
            x,v,a=transition(support,final,t-p.ends[3],.8)
        c[0]=x;cv[0]=v;ca[0]=a
        return phase,c,cv,ca,feet,fv,fa,stance
