"""Compiled form of the existing rolling contact equations, without robot I/O."""
import numpy as np
from numba import njit


@njit(cache=True)
def rolling_sole_step(vertices,ankles,ankle_velocity,foot_rotation,leg_omega,
                      rotation,gyro,specific_force,contacts,position,velocity,
                      old_local,anchors,has_anchor,absent,calls,dt,velocity_tau):
    previous=velocity.copy();points=np.empty((2,3));locals_=np.empty((2,3))
    world_rotations=np.empty((2,3,3));raw_velocity=np.zeros(3)
    height=0.;contact_count=0
    for k in range(2):
        world_rotation=rotation@foot_rotation[k];world_rotations[k]=world_rotation
        world_ankle=rotation@ankles[k];v=vertices[k]
        bottom=np.inf
        for j in range(len(v)):
            z=world_rotation[2,0]*v[j,0]+world_rotation[2,1]*v[j,1]+world_rotation[2,2]*v[j,2]+world_ankle[2]
            bottom=min(bottom,z)
        local=np.zeros(3);count=0
        for j in range(len(v)):
            z=world_rotation[2,0]*v[j,0]+world_rotation[2,1]*v[j,1]+world_rotation[2,2]*v[j,2]+world_ankle[2]
            if z<bottom+.0002:
                local+=v[j];count+=1
        local/=count;locals_[k]=local
        offset=foot_rotation[k]@local;body_point=ankles[k]+offset
        points[k]=rotation@body_point
        if contacts[k]:
            raw_velocity-=rotation@(np.cross(gyro,body_point)+ankle_velocity[k]+np.cross(leg_omega[k],offset))
            height-=bottom;contact_count+=1
    if contact_count:
        velocity=raw_velocity/contact_count
    if calls:position=position+.5*(previous+velocity)*dt
    if contact_count:position[2]=height/contact_count-.0006
    candidate=np.zeros(3);count=0
    for k in range(2):
        if not contacts[k]:
            absent[k]+=1
            if absent[k]>3:has_anchor[k]=False
            continue
        absent[k]=0
        if not has_anchor[k]:
            anchors[k]=position+points[k];anchors[k,2]=0.;has_anchor[k]=True
        else:
            anchors[k]+=world_rotations[k]@(locals_[k]-old_local[k])
        old_local[k]=locals_[k]
        candidate+=anchors[k]-points[k];count+=1
    if count:position=candidate/count;position[2]-=.0006
    acceleration=rotation@specific_force-np.array([0.,0.,9.81])
    prediction=previous+acceleration*dt
    blend=1-np.exp(-dt/velocity_tau) if contact_count else 0.
    velocity[:2]=(1-blend)*prediction[:2]+blend*velocity[:2]
    return position,velocity
