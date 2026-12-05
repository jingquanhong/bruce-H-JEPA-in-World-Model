"""Reconstruct one archived grounded COM response in private arrays only.

Seeds the recorded ground attitude at the reset, so this is a grounded response
audit, not an independent check of pre-ground attitude estimation. No devices,
robot shared memory, actuator workers, or network may be opened.
"""
import argparse,json,sys,os
from pathlib import Path
import numpy as np


def main(a):
    def audit(event,args):
        if event=='open' and isinstance(args[0],(str,bytes)) and os.fsdecode(args[0]).startswith(('/dev/tty','/dev/serial','/dev/shm','/dev/i2c','/dev/gpio')):
            raise RuntimeError('Robot interface forbidden in archived audit')
        if event=='socket.connect':raise RuntimeError('Network forbidden in archived audit')
    sys.addaudithook(audit)
    from native_wbc_private import load_source_models,build_native_state_model
    from native_rolling_sensor_estimator import NativeRollingSensorEstimator
    from hardware_condition_profile import predict_state
    from native_coordinate_kernels import urdf_to_native_state
    from scipy.spatial.transform import Rotation
    sys.path.insert(0,str(a.repo));load_source_models(a.repo)
    import Library.ROBOT_MODEL.BRUCE_kinematics as kin
    observer=NativeRollingSensorEstimator(a.repo,kin,geometry=a.geometry,velocity_lead=1.,moving_orientation_gain=.0001,compiled_odometry=True)
    model=build_native_state_model(a.repo)
    reset=json.loads((a.episode/'ground-reset.json').read_text());cfg=json.loads((a.episode/'runtime-source/config.json').read_text())
    cross=json.loads((a.episode/'cross-start.json').read_text())['monotonic']
    rows=np.load(a.episode/'raw-sensors.npz')['packets']
    reset_index=int(np.argmin(abs(rows[:,0]-reset['monotonic'])))
    start=max(0,reset_index-500);values=[]
    for i in range(start,len(rows)):
        raw=rows[i];packet=dict(timestamp_s=(i-start)*.002,joint_positions=raw[3:13],joint_velocities=raw[13:23],
            imu_ang_rate=raw[23:26],imu_acceleration=raw[26:29],foot_switches=raw[29:33])
        state=observer.update(packet,moving=raw[0]>=cross)
        if i==reset_index:
            observer.R=np.array(reset['rotation']);observer.gyro=packet['imu_ang_rate'].copy()
            state['base_pos']=observer.odometry.reset_ground_frame(observer.last_fk,observer.R);state['base_vel']=np.zeros(3)
        if i<reset_index or i%10:continue
        q=packet['joint_positions'];dq=observer.last_native_velocity;R=observer.R
        state['base_quat']=np.r_[Rotation.from_matrix(R).as_quat()[3],Rotation.from_matrix(R).as_quat()[:3]]
        state['base_ang']=R@observer.gyro
        state=predict_state(state,cfg['feedback_prediction_ms']*.001)
        q,dq=urdf_to_native_state(state['dof_pos'][6:16].copy(),state['dof_vel'][6:16].copy())
        R=Rotation.from_quat(np.r_[state['base_quat'][1:],state['base_quat'][0]]).as_matrix()
        est=model(q,dq,R,state['base_pos'],R.T@state['base_ang'],R.T@state['base_vel'],state['foot_switches'].astype(float),raw[0])
        values.append(np.r_[raw[0],est['com_position'],est['com_velocity'],est['right_ankle_position'],est['left_ankle_position']])
    keys=('com_position','com_velocity','right_ankle_position','left_ankle_position','right_foot_position','left_foot_position','body_rot_matrix','foot_contacts')
    (a.episode/'last-reconstructed-estimate.json').write_text(json.dumps({k:est[k].tolist() for k in keys},indent=2)+'\n')
    values=np.array(values);np.savez_compressed(a.episode/'grounded-com-response.npz',response=values)
    commands=[json.loads(s) for s in (a.episode/'task-commands.jsonl').read_text().splitlines()]
    selected=[r for r in commands if r['stage']=='crossing']
    report=dict(scope='Seeded-attitude archived grounded response reconstruction; no actuation',hardware_actuated=False,
        ground_reset_timestamp_error_s=float(abs(rows[reset_index,0]-reset['monotonic'])),
        reconstruction_assumptions=['Recorded ground attitude is seeded; prior orientation filter history is not validated',
            '500 prior packets warm velocity/contact filters; gyro filter state is approximated at reset'],records=len(values))
    if selected:
        first=selected[0];last=selected[-1]
        for label,r in [('cross_start',first),('exit',last)]:
            j=int(np.argmin(abs(values[:,0]-r['monotonic'])))
            report[label]=dict(time_from_cross_s=float(values[j,0]-cross),measured_com=values[j,1:4].tolist(),
                measured_velocity=values[j,4:7].tolist(),commanded_com=r['com'],gate=r.get('last_contact_gate'))
    (a.episode/'grounded-com-review.json').write_text(json.dumps(report,indent=2)+'\n');print(json.dumps(report))


if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__)
    for k in ('repo','geometry','episode'):p.add_argument('--'+k,type=Path,required=True)
    main(p.parse_args())
