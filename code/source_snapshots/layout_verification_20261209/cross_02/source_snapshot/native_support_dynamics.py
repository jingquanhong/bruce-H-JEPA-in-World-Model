"""Single-support COM velocity task consistent with the measured stance line.

During single support a line foot cannot independently impose lateral COM
acceleration. Let that motion follow LIP dynamics and capture it by footholds.
Forward COP is clamped to the stance toe/heel interval. No force input exists.
"""
import numpy as np


def support_velocity_task(position,velocity,support,omega,preview_acceleration,rotation):
    position=np.asarray(position);velocity=np.asarray(velocity);support=np.asarray(support)
    acceleration=np.zeros(3)
    cop_x=np.clip(position[0]-preview_acceleration[0]/omega**2,support[0]-.025,support[0]+.04)
    acceleration[:2]=omega**2*(position[:2]-np.array([cop_x,support[1]]))
    forward=np.asarray(rotation)[:2,0].copy();forward/=np.linalg.norm(forward)
    lateral=np.array([-forward[1],forward[0]])
    vf=float(forward@velocity[:2]);af=float(forward@acceleration[:2])
    small=vf+af/5.;large=vf+af/10.
    if abs(small)<.005:requested_forward=small
    elif abs(large)>=.005:requested_forward=large
    else:
        # At the saved controller's discontinuity no exact inverse need exist.
        # Choose the candidate with the smallest actual acceleration error.
        candidates=(small,large)
        actual=[(5. if abs(v)<.005 else 10.)*(v-vf) for v in candidates]
        requested_forward=candidates[int(abs(actual[1]-af)<abs(actual[0]-af))]
    desired=velocity.copy()
    desired[:2]=forward*requested_forward+lateral*(float(lateral@velocity[:2])+float(lateral@acceleration[:2])/5.)
    return desired,acceleration
