"""Physical-risk heuristics over trained multi-rate observed-state forecasts.

No outcome head, recorded future action or simulator state. Support rectangles
and LIP capture points are approximate planning costs, not safety certificates.
"""
import numpy as np
from hjepa_geometry_cost import latent_proprio,foot_bounds
from hjepa_predictive_feedback import native_estimate
from bruce_hardware_frames import motor_state


def observed_forecast(prediction,artifact,state_decoders,horizon):
    fine=latent_proprio(prediction[1],artifact)
    if horizon==12:return fine,np.arange(1,fine.shape[1]+1)*.02
    if horizon!=48:raise ValueError('Only trained0.24/.96s horizons supported')
    if fine.shape[1]==48:return fine,np.arange(1,49)*.02
    if state_decoders is None:raise ValueError('Long hierarchical forecast needs trained observation readouts')
    import bruce_hjepa as b
    parts=[fine];times=[np.arange(1,fine.shape[1]+1)*.02]
    for level,after in ((2,.24),(3,.48)):
        value=prediction[level];shape=value.shape
        decoded=b.apply_probe(value.reshape(-1,shape[-1]),state_decoders[level]).reshape(*shape[:-1],35)
        dt=.02*2**(level-1);t=np.arange(1,shape[1]+1)*dt;keep=t>after+1e-8
        parts.append(decoded[:,keep]);times.append(t[keep])
    observed=np.concatenate(parts,axis=1);t=np.concatenate(times)
    if not np.all(np.diff(t)>0) or abs(t[-1]-.96)>1e-8:raise ValueError('Invalid multi-rate forecast coverage')
    return observed,t


def risk(states,times,estimate,clock,height_map,geometry):
    p=np.asarray(states);t=np.asarray(times)
    if p.ndim!=2 or p.shape!=(len(t),35) or not np.isfinite(p).all():raise ValueError('Invalid observed-state forecast')
    if not np.all(np.diff(np.r_[0.,t])>0):raise ValueError('Forecast times must advance')
    norm=np.linalg.norm(p[:,20:24],axis=-1)
    if np.min(norm)<.25:raise ValueError('Unusable predicted quaternion')
    q=p[:,20:24]/norm[:,None];tilt=np.degrees(np.arccos(np.clip(1-2*np.square(q[:,1:3]).sum(1),-1,1)))
    bounds=foot_bounds(p);weights=np.diff(np.r_[0.,t]);weights=weights/weights.sum()
    penetration=np.zeros(len(t))
    if height_map is not None:
        occupied=height_map.query_foot_bounds(bounds)
        penetration=np.max(np.where(occupied>.008,np.maximum(0.,occupied+.003-bounds[:,:,0,2]),0.),axis=1)
    capture=[];unsupported=[];speeds=[];angles=[];velocities=[]
    for row,time,bound in zip(p,t,bounds):
        position,speed=motor_state(row[:10],row[10:20]);speeds.append(float(np.max(abs(speed))))
        lo=np.full(10,-2.98);hi=np.full(10,2.98);lo[[0,5]]=.02;hi[[0,5]]=np.pi-.02
        angles.append(float(np.maximum(lo-position,position-hi).clip(0).max()))
        est,_=native_estimate(row,estimate,clock+time)
        com=est['com_position'];v=est['com_velocity'];velocities.append(float(np.linalg.norm(v[:2])))
        contact=(row[30:32]>.5)&(bound[:,0,2]<.015)
        unsupported.append(not contact.any())
        if contact.any():
            lower=bound[contact,0,:2].min(0);upper=bound[contact,1,:2].max(0)
            omega=np.sqrt(9.81/max(.12,float(com[2])))
            xi=com[:2]+v[:2]/omega
            capture.append(float(np.linalg.norm(np.maximum(np.maximum(lower-xi,xi-upper),0.))))
        else:capture.append(.06)
    capture=np.asarray(capture);speeds=np.asarray(speeds);angles=np.asarray(angles);velocities=np.asarray(velocities)
    terms=dict(tilt=2*float(weights@((tilt/10)**2)),capture=2*float(weights@((capture/.03)**2)),
        collision=30*float(np.max(penetration))/max(.005,geometry['height']),
        motor_speed=5*float((max(0.,speeds.max()-8.)/2)**2),angle=500*float(np.max(angles)**2),
        unsupported=2*float(weights@np.asarray(unsupported,dtype=float)),
        penetration_floor=2*float(weights@(np.maximum(0.,-bounds[:,:,0,2].min(1)-.005)/.01)**2))
    # Progress is evaluated at the end of the trained forecast only. It does
    # not label the complete7s option successful or assume a stable landing.
    far=geometry['near']+geometry['depth']+.005
    terms['progress']=float((max(0.,far-float(bounds[-1,:,0,0].max()))/.1)**2)
    return float(sum(terms.values())),dict(terms=terms,peak_tilt_deg=float(tilt.max()),
        peak_capture_distance_m=float(capture.max()),peak_penetration_m=float(penetration.max()),
        peak_motor_speed_rad_s=float(speeds.max()),angle_violation_rad=float(angles.max()),
        unsupported_time_fraction=float(weights@np.asarray(unsupported,dtype=float)),
        residual_com_speed_m_s=float(velocities[-1]),horizon_s=float(t[-1]),samples=len(t),
        support_geometry='Outer axis-aligned rectangles, approximate risk only',
        torque_and_temperature_predicted=False,physical_safety_certificate=False)
