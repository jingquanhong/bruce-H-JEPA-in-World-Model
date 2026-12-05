"""No-slip rolling contact position anchors; no simulator translation inputs.

Anchors move between sole vertices using rigid-foot geometry when the contact
pivot changes. Slip and leg/IMU calibration remain unmeasured limitations.
"""
import numpy as np
from crossing_contact_estimator import ContactEstimator


class AnchoredContactEstimator(ContactEstimator):
    def __init__(self,*args):
        super().__init__(*args)
        self.anchors={};self.absent=np.zeros(2,dtype=int)

    def update(self,sensors,dt=.005):
        result=super().update(sensors,dt)
        candidates=[]
        for k,f in enumerate(self.frames):
            if not sensors['contact'][k]:
                self.absent[k]+=1
                if self.absent[k]>3:self.anchors.pop(k,None)
                continue
            self.absent[k]=0
            pose=self.data.oMf[f]
            world=self.vertices[k]@pose.rotation.T+pose.translation
            local=self.vertices[k][world[:,2]<world[:,2].min()+.0002].mean(0)
            point=pose.translation+pose.rotation@local
            if k not in self.anchors:
                anchor=self.position+point
                anchor[2]=0.
            else:
                previous,anchor=self.anchors[k]
                anchor=anchor+pose.rotation@(local-previous)
            self.anchors[k]=(local.copy(),anchor.copy())
            candidates.append(anchor-point)
        if candidates:
            self.position=np.mean(candidates,axis=0)
            self.position[2]-=.0006
        result['base_pos']=self.position.copy()
        return result
