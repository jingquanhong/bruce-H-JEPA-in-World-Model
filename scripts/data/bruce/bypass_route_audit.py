"""Evaluation-only horizontal foot/obstacle route audit, independent of height."""
import numpy as np


class BypassRouteAudit:
    def __init__(self,spec):
        self.bounds=[];self.samples=0;self.overlaps=np.zeros(2,dtype=int)
        for part in spec['parts']:
            if part['kind']=='box':
                center=np.asarray(part['position']);half=np.asarray(part['size'])/2
                self.bounds.append((center-half,center+half))
            else:
                vertices=np.asarray(part['vertices']);self.bounds.append((vertices.min(0),vertices.max(0)))

    def observe(self,lower,upper):
        lower=np.asarray(lower);upper=np.asarray(upper);overlap=np.zeros(2,dtype=bool)
        for lo,hi in self.bounds:
            overlap|=((upper[:,:2]>lo[:2]+1e-6)&(lower[:,:2]<hi[:2]-1e-6)).all(1)
        self.overlaps+=overlap;self.samples+=1

    def report(self):
        return dict(scope='Evaluation only; full-sole AABBs versus obstacle-part horizontal AABBs',
            sample_period_s=.001,samples=self.samples,foot_horizontal_overlap_samples=self.overlaps.tolist(),
            horizontal_detour_verified=bool(self.samples>0 and not self.overlaps.any()),
            limitation='Conservative part AABBs; sampled at1ms, not a continuous-time mathematical certificate',
            physics_truth_sent_to_controller=False)
