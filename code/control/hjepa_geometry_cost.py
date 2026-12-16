"""Foot volume and sensor height-map collision cost for imagined robot poses."""

from tools.project_paths import relocate as relocate_recorded_paths
from functools import lru_cache
import json
import numpy as np
from scipy.spatial.transform import Rotation


@lru_cache(maxsize=1)
def asset():
    from bruce_geometry_decoder import DEFAULT_GEOMETRY
    return relocate_recorded_paths(json.loads(DEFAULT_GEOMETRY.read_text()))


def latent_proprio(z,artifact):
    s=artifact['stats']['proprio']
    return np.asarray(z)[...,-35:]*np.maximum(s['std'],1e-6)+s['mean']


def foot_bounds(proprio):
    p=np.asarray(proprio,dtype=float);shape=p.shape[:-1];p=p.reshape(-1,35)
    q=p[:,20:24];q=q/np.linalg.norm(q,axis=1,keepdims=True)
    body=Rotation.from_quat(np.c_[q[:,1:],q[:,0]]).as_matrix();data=asset();bounds=[]
    for side,chain in enumerate(data['chains']):
        R=body.copy();position=p[:,32:35].copy()
        for j,joint in enumerate(chain):
            position+=np.einsum('nij,j->ni',R,np.asarray(joint['position']))
            R=R@np.asarray(joint['rotation'])@Rotation.from_rotvec(p[:,side*5+j,None]*np.asarray(joint['axis'])).as_matrix()
        v=np.einsum('nij,kj->nki',R,np.asarray(data['corners'][side]))+position[:,None]
        bounds.append(np.stack([v.min(1),v.max(1)],axis=1))
    return np.stack(bounds,1).reshape(shape+(2,2,3))


def map_cost(z,artifact,height_map):
    bounds=foot_bounds(latent_proprio(z,artifact))
    obstacle=height_map.query_foot_bounds(bounds)
    penetration=np.where(obstacle>.008,np.maximum(0.,obstacle+.003-bounds[...,0,2]),0.)
    return penetration.max(axis=(1,2)),bounds
