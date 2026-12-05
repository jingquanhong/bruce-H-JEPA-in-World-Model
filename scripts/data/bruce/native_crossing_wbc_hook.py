"""Native WBC, observed joint speeds, one guarded force-mode command writer."""
import json,time,traceback,types,os
import numpy as np
from native_crossing_runtime import paths,atomic,observed_leg,ObservedLegView,check_fresh,heartbeat,prepare_fixed_sparse_pattern
from native_crossing_drive import NativeDriveBridge


def __getattr__(name):
    if name=='MM':
        from Play.Walking import low_level as native
        return native.MM
    raise AttributeError(name)


def main_loop():
    # The existing native warmup temporarily supplies private MM here.
    from Play.Walking import low_level as native
    old=native.MM;native.MM=globals().get('MM',old)
    try:return native.main_loop()
    finally:native.MM=old


def install(native):
    root,folder=paths();real=native.MM;observed=observed_leg(folder)
    cfg=json.loads((root/'config.json').read_text())
    class SnapshotView:
        def __init__(self,original):self.original=original;self.last=None
        def get(self):
            self.last=self.original.get();return self.last
        def __getattr__(self,key):return getattr(self.original,key)
    class MemoryView:
        LEG_STATE=SnapshotView(ObservedLegView(real.LEG_STATE,observed))
        ESTIMATOR_STATE=SnapshotView(real.ESTIMATOR_STATE)
        PLANNER_COMMAND=SnapshotView(real.PLANNER_COMMAND)
        def __getattr__(self,key):return getattr(real,key)
    view=MemoryView();native.MM=view;native.RDS.MM=view
    if cfg.get('contact_aware_wbc',False):
        from native_contact_constraints import wrap_native_contact_tasks
        native.cost_update,native.constraint_update=wrap_native_contact_tasks(native.cost_update,native.constraint_update,
            lambda:view.ESTIMATOR_STATE.last['foot_contacts'],stance_pitch_weight=cfg.get('stance_pitch_weight',0.))
    if cfg.get('stance_yaw_constraint',False):
        from native_stance_yaw import wrap_stance_yaw_constraint
        native.constraint_update=wrap_stance_yaw_constraint(native.constraint_update,
            lambda:view.LEG_STATE.last,lambda:int(view.PLANNER_COMMAND.last['phase'][0]),preparation_only=cfg.get('stance_yaw_preparation_only',False))
    prepare_fixed_sparse_pattern(native)
    original=real.LEG_COMMAND.set;bridge=NativeDriveBridge();previous=[None];initial=[None]
    stream=(folder/'actual-motor-commands.jsonl').open('x',buffering=1)
    def write(data,*args,**kwargs):
        if (cfg.get('consistent_swing_velocity',False) or cfg.get('stance_yaw_zero_ff',False)) and all(key in data for key in ('goal_positions','goal_velocities','goal_torques')):
            try:
                from native_swing_velocity import condition_native_command
                import Library.ROBOT_MODEL.BRUCE_kinematics as kin
                if view.ESTIMATOR_STATE.last is None or view.PLANNER_COMMAND.last is None:
                    raise RuntimeError('No WBC state/task snapshot for swing derivative')
                data=condition_native_command(kin,data,view.ESTIMATOR_STATE.last,view.PLANNER_COMMAND.last,
                    consistent_swing=cfg.get('consistent_swing_velocity',False),stance_yaw_zero_ff=cfg.get('stance_yaw_zero_ff',False))
            except BaseException as exc:
                atomic(folder/'motor-command-fault.json',dict(reason=repr(exc),monotonic=time.monotonic()))
                if os.environ.get('BRUCE_CROSSING_SHADOW')!='1':original({'damping':np.ones(1)},opt='only')
                raise
        if os.environ.get('BRUCE_CROSSING_SHADOW')=='1':
            if all(key in data for key in ('goal_positions','goal_velocities','goal_torques')):
                if not all(np.isfinite(data[key]).all() for key in ('goal_positions','goal_velocities','goal_torques')):
                    raise RuntimeError('Nonfinite discarded WBC output')
                stream.write(json.dumps(dict(monotonic=time.monotonic(),discarded=True,
                    goal_positions=data['goal_positions'].tolist(),goal_torques=data['goal_torques'].tolist()))+'\n')
            return None  # Includes damping/enable requests: no LEG_COMMAND writes.
        if not all(key in data for key in ('goal_positions','goal_velocities','goal_torques')) or not data.get('BEAR_enable',[0])[0]:
            return original(data,*args,**kwargs)
        now=time.monotonic();leg=real.LEG_STATE.get();sense=real.SENSE_STATE.get();est=real.ESTIMATOR_STATE.get()
        try:
            check_fresh(leg,sense);heartbeat(folder)
            if previous[0] is not None and now-previous[0]>.015:raise RuntimeError('Motor command publication gap exceeds 15 ms')
            previous[0]=now
            tilt=float(np.degrees(np.arccos(np.clip(est['body_rot_matrix'][2,2],-1,1))))
            if tilt>20:raise RuntimeError('Fused tilt exceeds 20 degrees')
            if initial[0] is None:
                latest=json.loads((folder/'motor-latest.json').read_text())
                if now-latest['monotonic']>.1:raise RuntimeError('Initial motor-current telemetry stale')
                column=latest['read_registers'].index('present_iq')
                initial[0]=.35*np.array([row[0][column] for row in latest['values']])
            out,drive,torque=bridge.command(data,leg,now,initial[0]);out['time_stamp']=np.array([time.time()])
            result=original(out,*args,**kwargs)
            stream.write(json.dumps(dict(monotonic=now,raw_motor_request=drive.tolist(),
                requested_total_torque_Nm=torque.tolist(),measured_q_dh=leg['joint_positions'].tolist(),
                measured_dq_dh=leg['joint_velocities'].tolist(),phase=float(real.PLANNER_COMMAND.get()['phase'][0]),tilt_deg=tilt))+'\n')
            return result
        except BaseException as exc:
            from bruce_hardware_frames import NATIVE_DH_TO_BEAR as D
            atomic(folder/'motor-command-fault.json',dict(reason=repr(exc),monotonic=now,
                measured_raw_velocity=(D@leg['joint_velocities']).tolist(),requested_raw_velocity=(D@data['goal_velocities']).tolist(),
                measured_q_dh=leg['joint_positions'].tolist(),requested_q_dh=data['goal_positions'].tolist()))
            original({'damping':np.ones(1)},opt='only');raise
    real.LEG_COMMAND.set=write


if __name__=='__main__':
    from Play.Walking import low_level as native
    native.RDS.BRUCE().clear_thread_state('low_level')
    try:install(native);native.main_loop()
    except (KeyboardInterrupt,native.RDS.ThreadStopException):native.MM.THREAD_STATE.set({'low_level':np.zeros(1)},opt='only')
    except BaseException:
        traceback.print_exc();native.MM.THREAD_STATE.set({'low_level':np.array([2.])},opt='only')
