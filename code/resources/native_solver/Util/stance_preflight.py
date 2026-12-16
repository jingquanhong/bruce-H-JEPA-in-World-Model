"""Measure a quiet straight-walking start; no hardware writes."""
import numpy as np

# Encoder/model offsets observed in the first 12 stationary samples of the
# operator-confirmed successful 12-second straight walk. These are model
# reference angles, not a measurement of the actual floor slope.
REFERENCE_RECORD = 'imu-straight-trim-observation-1794846660364066093.json'
REFERENCE_PITCH_ROLL_DEG = {
    'right': np.array([0.5657818987469735, -2.0041503734232893]),
    'left': np.array([3.7074356193722813, 2.3326017802087184]),
}
MAX_REFERENCE_DEVIATION_DEG = 2.5


def measure(estimate, contacts):
    r=np.asarray(estimate['body_rot_matrix'],dtype=float)
    if r.shape!=(3,3) or not np.isfinite(r).all(): raise ValueError('Invalid body orientation')
    contacts=np.asarray(contacts,dtype=float)
    if contacts.shape!=(4,) or not np.isfinite(contacts).all(): raise ValueError('Invalid contacts')
    tilt=float(np.degrees(np.arccos(np.clip(r[2,2],-1,1))))
    spacing=float((r.T@(np.asarray(estimate['left_foot_position'])-estimate['right_foot_position']))[1])
    speed=float(np.linalg.norm(np.asarray(estimate['com_velocity'])[:2]))
    heading=float(np.arctan2(r[1,0],r[0,0])); feet={}
    for side in ('right','left'):
        f=np.asarray(estimate[side+'_foot_rot_matrix'],dtype=float)
        if f.shape!=(3,3) or not np.isfinite(f).all(): raise ValueError('Invalid foot orientation')
        yaw=float(np.arctan2(f[1,0],f[0,0]))
        error=float(np.degrees(np.arctan2(np.sin(yaw-heading),np.cos(yaw-heading))))
        pitch_roll=np.degrees([np.arcsin(np.clip(-f[2,0],-1.,1.)),np.arctan2(f[2,1],f[2,2])])
        deviation=float(np.linalg.norm(pitch_roll-REFERENCE_PITCH_ROLL_DEG[side]))
        feet[side]=dict(yaw_error_deg=error,tilt_deg=float(np.degrees(np.arccos(np.clip(f[2,2],-1,1)))),
                        pitch_roll_deg=pitch_roll.tolist(),reference_deviation_deg=deviation)
    errors=[]
    if not np.all(contacts>.5): errors.append('all four contacts are required')
    if not np.isfinite(speed) or speed>.025: errors.append('CoM is moving')
    if tilt>1.25: errors.append('torso tilt exceeds reference envelope')
    if not .16<=spacing<=.21: errors.append('measured stance width outside reference envelope')
    if any(abs(v['yaw_error_deg'])>3. or v['reference_deviation_deg']>MAX_REFERENCE_DEVIATION_DEG for v in feet.values()):
        errors.append('foot heading or tilt differs from verified start reference')
    return dict(ready=not errors,errors=errors,tilt_deg=tilt,spacing_m=spacing,
                horizontal_speed_m_s=speed,contacts=contacts.tolist(),feet=feet)
