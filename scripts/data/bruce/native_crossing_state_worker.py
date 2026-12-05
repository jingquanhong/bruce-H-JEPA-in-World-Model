"""Sensor-only rolling contact estimator/model for the isolated native trial."""
import json,os,signal,time,traceback
from pathlib import Path
import numpy as np
from native_crossing_runtime import paths,atomic,observed_leg,check_fresh,heartbeat
from native_wbc_private import build_native_state_model
from native_rolling_sensor_estimator import NativeRollingSensorEstimator


def make_observer(root):
    import Library.ROBOT_MODEL.BRUCE_kinematics as kin
    cfg=json.loads((root/'config.json').read_text())
    return NativeRollingSensorEstimator(Path('/home/khadas/BRUCE/BRUCE-OP'),kin,
        geometry=root/'geometry.json',velocity_lead=float(cfg.get('velocity_lead',1.)),
        velocity_smoothing_tau=float(cfg.get('velocity_smoothing_tau',0.)),
        velocity_tau_s=float(cfg.get('contact_velocity_tau',.02)),
        moving_orientation_gain=float(cfg.get('moving_orientation_gain',.0001)),compiled_filters=True,compiled_odometry=True)


def warm():
    from native_coordinate_kernels import urdf_to_native_state
    urdf_to_native_state(np.zeros(10),np.zeros(10))
    root,_=paths();fixture=json.loads((root/'fixture.json').read_text())
    model=build_native_state_model(Path('/home/khadas/BRUCE/BRUCE-OP'));observer=make_observer(root)
    for index in range(10):
        packet=dict(timestamp_s=index*.002,joint_positions=np.array(fixture['LEG_STATE']['joint_positions']),
            joint_velocities=np.zeros(10),imu_ang_rate=np.zeros(3),imu_acceleration=np.array([0.,0.,9.81]),foot_switches=np.ones(4))
        state=observer.update(packet)
        model(packet['joint_positions'],observer.last_native_velocity,observer.R,state['base_pos'],observer.gyro,
            observer.R.T@state['base_vel'],state['foot_switches'].astype(float),index*.002,observer.last_fk)
    return model


# Executed by native preload, before enabling motors. No robot memory writes.
MODEL=warm() if 'BRUCE_CROSSING_BUNDLE' in os.environ else None


def main():
    import Startups.memory_manager as mm
    root,folder=paths();observer=make_observer(root);out=observed_leg(folder)
    prediction=json.loads((root/'config.json').read_text())['feedback_prediction_ms']*.001
    stop=[False]
    for sig in (signal.SIGTERM,signal.SIGINT):signal.signal(sig,lambda *_:stop.__setitem__(0,True))
    start=time.monotonic();deadline=start;index=0;last_publish=0.;durations=[];records=[];fault=None
    try:
        while not stop[0]:
            begin=time.monotonic();leg=mm.LEG_STATE.get();sense=mm.SENSE_STATE.get()
            check_fresh(leg,sense);heartbeat(folder)
            packet=dict(timestamp_s=index*.002,joint_positions=leg['joint_positions'],joint_velocities=leg['joint_velocities'],
                imu_ang_rate=sense['imu_ang_rate'],imu_acceleration=sense['imu_acceleration'],foot_switches=sense['foot_contacts'])
            moving=bool(mm.PLANNER_COMMAND.get()['mode'][0])
            state=observer.update(packet,moving=moving)
            if (folder/'reset-ground').exists() and not (folder/'ground-reset.json').exists():
                # Operator grounding and stationary double-contact are both
                # required. A transient switch closure cannot request a reset.
                try:position=observer.reset_ground_frame(align_heading=True)
                except RuntimeError:pass
                else:
                    state['base_pos']=position;state['base_vel']=np.zeros(3)
                    from scipy.spatial.transform import Rotation
                    quat=Rotation.from_matrix(observer.R).as_quat()
                    state['base_quat']=np.r_[quat[3],quat[:3]]
                    state['base_ang']=observer.R@observer.gyro
                    state['base_acc']=observer.R@packet['imu_acceleration']-np.array([0.,0.,9.81])
                    atomic(folder/'ground-reset.json',dict(monotonic=begin,position=position.tolist(),rotation=observer.R.tolist(),
                        removed_heading_rad=observer.last_heading_reset_yaw_rad))
            q=packet['joint_positions'];dq=observer.last_native_velocity;R=observer.R;fk=observer.last_fk
            if prediction:
                from hardware_condition_profile import predict_state
                from native_coordinate_kernels import urdf_to_native_state
                from scipy.spatial.transform import Rotation
                state=predict_state(state,prediction)
                q,dq=urdf_to_native_state(state['dof_pos'][6:16].copy(),state['dof_vel'][6:16].copy())
                R=Rotation.from_quat(np.r_[state['base_quat'][1:],state['base_quat'][0]]).as_matrix();fk=None
            estimate=MODEL(q,dq,R,state['base_pos'],R.T@state['base_ang'],
                R.T@state['base_vel'],state['foot_switches'].astype(float),begin-start,fk)
            mm.ESTIMATOR_STATE.set(estimate)
            out.set(dict(time_stamp=np.array([time.time()]),joint_positions=q,joint_velocities=dq))
            index+=1;duration=1000*(time.monotonic()-begin);durations.append(duration)
            records.append(np.r_[begin,float(leg['time_stamp'][0]),float(sense['time_stamp'][0]),
                packet['joint_positions'],packet['joint_velocities'],packet['imu_ang_rate'],packet['imu_acceleration'],packet['foot_switches']])
            if begin-last_publish>.05:
                mm.THREAD_STATE.set({'estimation':np.ones(1)},opt='only')
                atomic(folder/'sensor-state.json',dict(monotonic=begin,updates=index,compute_p95_ms=float(np.percentile(durations[-200:],95)),ground_reset=(folder/'ground-reset.json').exists()))
                last_publish=begin
            deadline+=.002;remaining=deadline-time.monotonic()
            if remaining>0:time.sleep(remaining)
            elif remaining<-.015:raise RuntimeError('Estimator fell more than 15 ms behind')
    except BaseException as exc:
        fault=repr(exc);atomic(folder/'sensor-fault.json',dict(reason=fault));traceback.print_exc()
    finally:
        np.savez_compressed(folder/'raw-sensors.npz',packets=np.asarray(records),compute_ms=np.asarray(durations))
        mm.THREAD_STATE.set({'estimation':np.array([2. if fault else 0.])},opt='only')


if __name__=='__main__':main()
