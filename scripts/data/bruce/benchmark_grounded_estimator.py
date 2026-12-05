"""Replay recorded encoder/IMU/contact packets; no devices or motor commands."""
import os
for key in ('OPENBLAS_NUM_THREADS','OMP_NUM_THREADS','MKL_NUM_THREADS','NUMBA_NUM_THREADS'):os.environ[key]='1'
import argparse,json,sys,time
from pathlib import Path
import numpy as np
from scipy.spatial.transform import Rotation
from native_rolling_sensor_estimator import NativeRollingSensorEstimator
from native_coordinate_kernels import urdf_to_native_state
from native_wbc_private import build_native_state_model
from hardware_condition_profile import predict_state


def main():
    p=argparse.ArgumentParser(description=__doc__)
    for name in ('repo','geometry','packets','out'):p.add_argument('--'+name,type=Path,required=True)
    a=p.parse_args();sys.path.insert(0,str(a.repo))
    import Library.ROBOT_MODEL.BRUCE_kinematics as kin
    source=np.load(a.packets)['packets'][-500:]
    model=build_native_state_model(a.repo);report={'motor_commands_written':0,'cases':{}};outputs={}
    for compiled in (False,True):
        observer=NativeRollingSensorEstimator(a.repo,kin,geometry=a.geometry,velocity_lead=1.,moving_orientation_gain=.0001,
            compiled_filters=True,compiled_odometry=compiled)
        times=[];rows=[]
        for i in range(1500):
            raw=source[i%len(source)]
            packet=dict(timestamp_s=i*.002,joint_positions=raw[3:13].copy(),joint_velocities=raw[13:23].copy(),
                imu_ang_rate=raw[23:26].copy(),imu_acceleration=raw[26:29].copy(),foot_switches=raw[29:33].copy())
            begin=time.perf_counter();state=observer.update(packet)
            state=predict_state(state,.006)
            q,dq=urdf_to_native_state(state['dof_pos'][6:16].copy(),state['dof_vel'][6:16].copy())
            R=Rotation.from_quat(np.r_[state['base_quat'][1:],state['base_quat'][0]]).as_matrix()
            est=model(q,dq,R,state['base_pos'],R.T@state['base_ang'],R.T@state['base_vel'],state['foot_switches'].astype(float),i*.002,None)
            elapsed=1000*(time.perf_counter()-begin)
            rows.append(np.r_[est['com_position'],est['com_velocity'],state['base_pos'],state['base_vel']])
            if i>=500:times.append(elapsed)
        key='compiled' if compiled else 'reference';outputs[key]=np.asarray(rows)
        report['cases'][key]=dict(samples=len(times),median_ms=float(np.median(times)),p95_ms=float(np.percentile(times,95)),max_ms=float(max(times)))
    difference=float(np.max(abs(outputs['compiled']-outputs['reference'])))
    report['max_state_difference']=difference;report['state_parity_passed']=difference<1e-10
    a.out.write_text(json.dumps(report,indent=2)+'\n');print(json.dumps(report),flush=True)
    if not report['state_parity_passed']:raise RuntimeError('Compiled grounded replay changed the state estimates')


if __name__=='__main__':main()
