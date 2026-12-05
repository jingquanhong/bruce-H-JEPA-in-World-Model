"""Same observable tasks as physics simulation; never writes motor commands."""
import json,signal,time,traceback
from types import SimpleNamespace
import numpy as np
from native_crossing_tasks import NativeCrossingTasks
from native_crossing_runtime import paths,atomic,heartbeat
from motor_balance_handoff import StableBalanceGate


def main():
    import Startups.memory_manager as mm
    root,folder=paths();cfg=SimpleNamespace(**json.loads((root/'config.json').read_text()))
    fixture=json.loads((root/'fixture.json').read_text())
    tasks=NativeCrossingTasks(cfg,fixture['PLANNER_COMMAND'])
    stable=StableBalanceGate(seconds=1.);prepared_stable=StableBalanceGate(seconds=1.);settled=StableBalanceGate(seconds=1.)
    start=time.monotonic();deadline=start;previous=start;last_publish=0.;active=False;fault=None;stop=[False];updates=0
    stream=(folder/'task-commands.jsonl').open('x')
    for sig in (signal.SIGTERM,signal.SIGINT):signal.signal(sig,lambda *_:stop.__setitem__(0,True))
    try:
        while not stop[0]:
            now=time.monotonic();dt=.002 if not updates else now-previous;previous=now
            heartbeat(folder)
            if not 0<dt<=.015:raise RuntimeError('Planner period exceeded 15 ms')
            est=mm.ESTIMATOR_STATE.get();leg=mm.LEG_STATE.get();sense=mm.SENSE_STATE.get()
            from native_crossing_runtime import check_fresh
            check_fresh(leg,sense)
            contacts=np.asarray(est['foot_contacts']).reshape(2,2).any(axis=1)
            tilt=float(np.degrees(np.arccos(np.clip(est['body_rot_matrix'][2,2],-1,1))))
            ready=bool(mm.THREAD_STATE.get()['low_level'][0]==1)
            requested=(folder/'prepare-crossing').exists()
            balanced=stable.update(now,contacts,tilt,est['body_ang_rate'],leg['joint_velocities'],ready)
            prepare_ready=prepared_stable.update(now,contacts,tilt,est['body_ang_rate'],leg['joint_velocities'],
                ready and requested and tasks.hold_ready and np.linalg.norm(est['com_velocity'])<.03)
            command=tasks.update(est,{},now-start,active=active,dt=dt,balance_ready=ready and requested)
            command['time_stamp']=np.array([time.time()]);mm.PLANNER_COMMAND.set(command)
            mm.THREAD_STATE.set({'high_level':np.ones(1)},opt='only')
            if tasks.plan is None and prepare_ready:
                tasks.prepare(est)
                atomic(folder/'preview-ready.json',dict(monotonic=time.monotonic(),feet0=tasks.plan.feet0.tolist(),com0=tasks.plan.com0.tolist()))
                # Build is intentionally outside the motor/WBC thread. Its
                # previous standing reference remains valid while it solves.
                deadline=time.monotonic();previous=deadline
                now=deadline
            if not active and tasks.plan is not None and prepare_ready and (folder/'cross-once').exists():
                active=True;(folder/'cross-once').rename(folder/'cross-consumed')
                atomic(folder/'cross-start.json',dict(monotonic=now,stable_window_s=1.,native_wbc_used=True,motor_playback=False))
            if tasks.gate_fault:raise RuntimeError('Observable contact/DCM gate timed out')
            stage='preparing_crossing' if requested else 'balanced_ready' if balanced else 'standing_before'
            stable_after=False
            if active:
                stage='landing_balance' if tasks.plan_clock>=tasks.plan.ends[3] else 'crossing'
                if stage=='landing_balance':
                    stable_after=settled.update(now,contacts,tilt,est['body_ang_rate'],leg['joint_velocities'])
            if now-last_publish>.02:
                state=dict(monotonic=now,stage=stage,plan_clock_s=tasks.plan_clock,phase=int(command['phase'][0]),
                    tilt_deg=tilt,contacts=contacts.tolist(),stable_before=balanced,stable_after=stable_after,hardware_crossing_success_verified=False)
                state['load_state_source']='operator_confirmation_not_force_measurement' if (folder/'operator-load-confirmation.json').exists() else 'unconfirmed'
                state['gate_wait_s']=tasks.gate_wait
                state['last_contact_gate']=tasks.gates[-1] if tasks.gates else None
                state['lift_wait_control']=tasks.last_lift_wait
                state['next_operator_command']='cross --feet-loaded' if stage=='balanced_ready' else None
                atomic(folder/'crossing-state.json',state)
                stream.write(json.dumps(dict(state,com=command['com_position'].tolist(),com_velocity=command['com_velocity'].tolist(),
                    measured_com=est['com_position'].tolist(),measured_com_velocity=est['com_velocity'].tolist(),
                    right_foot=command['right_foot_position'].tolist(),left_foot=command['left_foot_position'].tolist()))+'\n');stream.flush()
                last_publish=now
            updates+=1;deadline+=.002;remaining=deadline-time.monotonic()
            if remaining>0:time.sleep(remaining)
            elif remaining<-.015:raise RuntimeError('Planner fell more than 15 ms behind')
    except BaseException as exc:
        fault=repr(exc);atomic(folder/'planner-fault.json',dict(reason=fault,plan_clock_s=tasks.plan_clock,
            last_contact_gate=tasks.gates[-1] if tasks.gates else None));traceback.print_exc()
    finally:
        stream.close();mm.THREAD_STATE.set({'high_level':np.array([2. if fault else 0.])},opt='only')


if __name__=='__main__':main()
