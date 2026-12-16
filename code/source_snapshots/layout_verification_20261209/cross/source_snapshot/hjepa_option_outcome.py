"""Train-only outcome readout of imagined physical trajectories, no PPO.

This supervised feasibility readout is separate from JEPA's self-supervised
dynamics loss. Its probability is an empirical score, never a safety guarantee.
"""
import numpy as np
import torch
from hjepa_geometry_cost import latent_proprio
from bruce_geometry_decoder import decode_latent_geometry

EXPERT_OPTIONS=[dict(clearance=.02,bias=[0.,0.]),dict(clearance=.001,bias=[0.,0.]),
    dict(clearance=.04,bias=[0.,0.]),dict(clearance=.02,bias=[.02,-.02])]


def features(predictions,cfg,artifact,geometry,parameters):
    p=latent_proprio(predictions[1],artifact);g=decode_latent_geometry(predictions[1],cfg,artifact)
    rows=[]
    h=float(geometry['height'])
    for i,q in enumerate(parameters):
        c=float(q['clearance']);x,y=q['bias']
        rows.append(np.r_[g[i].mean(0),g[i,-1],g[i,:,6:8].max(0),p[i,-1,27:30],
            abs(p[i,:,24:27]).max(0),abs(p[i,:,10:20]).max(0),
            h,geometry['depth'],geometry['near'],geometry['width'],c,x,y,h*c,c*c,h*x,h*y])
    return np.asarray(rows,dtype='f4')


class OptionOutcomeProbe:
    def __init__(self,path,checkpoint_sha):
        self.artifact=torch.load(path,map_location='cpu',weights_only=False)
        if self.artifact['checkpoint_sha256']!=checkpoint_sha:raise ValueError('Outcome readout/checkpoint mismatch')

    def success_probability(self,predictions,cfg,artifact,geometry,parameters):
        x=features(predictions,cfg,artifact,geometry,parameters)
        z=(x-self.artifact['mean'])/self.artifact['std']
        logits=np.clip(z@self.artifact['coefficient']+self.artifact['intercept'],-30,30)
        return 1/(1+np.exp(-logits))
