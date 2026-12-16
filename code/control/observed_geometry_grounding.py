"""Differentiable URDF foot centers from observed joints/IMU/rolling position.

Training targets are recorded observations, never simulator truth or success
labels. The geometry is the same no-arm URDF used by the physical simulator.
"""

from tools.project_paths import relocate as relocate_recorded_paths
from functools import lru_cache
import json
from pathlib import Path
import torch


@lru_cache(maxsize=1)
def geometry_asset():
    return relocate_recorded_paths(json.loads((Path(__file__).parent/'assets/hjepa_urdf_foot_geometry.json').read_text()))


def foot_centers(p):
    shape=p.shape[:-1];p=p.reshape(-1,35);q=p[:,20:24]
    q=q/torch.linalg.vector_norm(q,dim=-1,keepdim=True).clamp_min(1e-6)
    w,x,y,z=q.unbind(-1)
    R=torch.stack([1-2*(y*y+z*z),2*(x*y-z*w),2*(x*z+y*w),
        2*(x*y+z*w),1-2*(x*x+z*z),2*(y*z-x*w),
        2*(x*z-y*w),2*(y*z+x*w),1-2*(x*x+y*y)],-1).reshape(-1,3,3)
    asset=geometry_asset();result=[];eye=torch.eye(3,device=p.device,dtype=p.dtype)
    for side,chain in enumerate(asset['chains']):
        rotation=R;position=p[:,32:35]
        for j,joint in enumerate(chain):
            origin=p.new_tensor(joint['position']);fixed=p.new_tensor(joint['rotation']);axis=p.new_tensor(joint['axis'])
            position=position+(rotation@origin[:,None]).squeeze(-1)
            ax,ay,az=axis.unbind();zero=ax*0
            skew=torch.stack([zero,-az,ay,az,zero,-ax,-ay,ax,zero]).reshape(3,3)
            angle=p[:,side*5+j,None,None]
            turn=eye+angle.sin()*skew+(1-angle.cos())*(skew@skew)
            rotation=rotation@fixed@turn
        center=p.new_tensor(asset['corners'][side]).mean(0)
        result.append(position+(rotation@center[:,None]).squeeze(-1))
    return torch.stack(result,1).reshape(*shape,2,3)


def aligned_targets(raw,level,history,rollout):
    stride=2**(level-1)
    index=torch.arange(history,history+rollout,device=raw.device)*stride
    if int(index[-1])>=raw.shape[1]:raise ValueError('Incomplete future target; never pad')
    return raw.index_select(1,index)
