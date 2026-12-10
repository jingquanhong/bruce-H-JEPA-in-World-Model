"""Deterministic foot geometry from observable pose and joint coordinates.

No simulator or learned probe. The geometry asset is exported from the actual
URDF, using the same conservative foot corners as the physical evaluator.
"""

from tools.project_paths import relocate as relocate_recorded_paths
import json
from pathlib import Path
import numpy as np
from scipy.spatial.transform import Rotation

DEFAULT_GEOMETRY=Path(__file__).resolve().parents[1]/'control/assets/hjepa_urdf_foot_geometry.json'


def decode_geometry(proprio, geometry=DEFAULT_GEOMETRY):
    p=np.asarray(proprio,dtype=float)
    if p.shape[-1]!=35 or not np.isfinite(p).all():
        raise ValueError('Need finite q10,dq10,quat4,gyro3,velocity3,contacts2,observed-position3')
    shape=p.shape[:-1];p=p.reshape(-1,35)
    q=p[:,20:24];norm=np.linalg.norm(q,axis=1)
    if np.any(norm<.25):raise ValueError('Predicted orientation is outside a usable quaternion neighborhood')
    q=q/norm[:,None]
    body=Rotation.from_quat(np.c_[q[:,1:],q[:,0]]).as_matrix()
    asset=relocate_recorded_paths(json.loads(Path(geometry).read_text())) if not isinstance(geometry,dict) else geometry
    bounds=[]
    for side,chain in enumerate(asset['chains']):
        R=body.copy();position=p[:,32:35].copy()
        for j,joint in enumerate(chain):
            origin=np.asarray(joint['position']);fixed=np.asarray(joint['rotation']);axis=np.asarray(joint['axis'])
            position+=np.einsum('nij,j->ni',R,origin)
            R=R@fixed
            turn=Rotation.from_rotvec(p[:,side*5+j,None]*axis).as_matrix()
            R=R@turn
        vertices=np.einsum('nij,kj->nki',R,np.asarray(asset['corners'][side]))+position[:,None]
        bounds.append(np.stack([vertices.min(1),vertices.max(1)],1))
    bounds=np.stack(bounds,1)
    tilt=np.degrees(np.arccos(np.clip(body[:,2,2],-1,1)))
    target=np.c_[p[:,32],tilt,bounds[:,:,0,0],bounds[:,:,1,0],bounds[:,:,0,2]]
    return target.reshape(shape+(8,))


def decode_latent_geometry(latents,cfg,artifact,geometry=DEFAULT_GEOMETRY):
    if not cfg.get('bruce_identity_proprio',False):
        raise ValueError('Kinematic latent decoding requires an identity proprio stream')
    p=np.asarray(latents)[...,-35:]
    stats=artifact['stats']['proprio']
    raw=p*np.maximum(np.asarray(stats['std']),1e-6)+np.asarray(stats['mean'])
    return decode_geometry(raw,geometry)


def constant_velocity_geometry(current,horizon,dt=.02):
    """Causal baseline using only the last measured joint/body velocities."""
    current=np.asarray(current,dtype=float)
    future=np.repeat(current[None],horizon,axis=0)
    time=dt*np.arange(1,horizon+1)
    future[:,:10]+=time[:,None]*current[10:20]
    future[:,32:35]+=time[:,None]*current[27:30]
    q=current[20:24];q=q/np.linalg.norm(q)
    R=Rotation.from_quat(np.r_[q[1:],q[0]])
    predicted=Rotation.from_rotvec(time[:,None]*current[24:27])*R
    xyzw=predicted.as_quat();future[:,20:24]=np.c_[xyzw[:,3],xyzw[:,:3]]
    return decode_geometry(future)
