"""Bounded gravity trim in native position hold; no enable or mode writes.

Explicit --apply requires an already grounded, supervised position-hold session.
Only knee/ankle position goals move, at <=0.02rad/s and <=0.18rad offset.
Stops updating on a failed guard; existing supervisor remains the motor owner.
"""
import argparse,json,sys,time
from pathlib import Path
import numpy as np


def main():
    p=argparse.ArgumentParser(description=__doc__);p.add_argument('--session',type=Path,required=True)
    p.add_argument('--root',type=Path,required=True);p.add_argument('--apply',action='store_true');a=p.parse_args()
    if not a.session.is_dir() or not (a.session/'heartbeat').exists():
        raise RuntimeError('Require a live supervisor session before reading or writing commands')
    sys.path.insert(0,'/home/khadas/BRUCE/BRUCE-OP');sys.path.insert(0,str(a.root))
    import Startups.memory_manager as mm
    from bruce_hardware_frames import urdf_to_native,NATIVE_DH_TO_BEAR,MOTOR_TO_DH_OFFSET
    with np.load(a.root/'recorded_feedback.npz') as f:target=urdf_to_native(f['initial_row'][6:16])
    initial=mm.LEG_COMMAND.get()['goal_positions'].copy();goal=initial.copy()
    selected=np.array([3,4,8,9]);started=time.monotonic();previous=started;stable=None;rows=[];reason='timeout';passed=False
    previous_est=None;last_est_change=started
    try:
        while time.monotonic()-started<15:
            now=time.monotonic();dt=min(.04,max(.001,now-previous));previous=now
            leg=mm.LEG_STATE.get();cmd=mm.LEG_COMMAND.get();sense=mm.SENSE_STATE.get();est=mm.ESTIMATOR_STATE.get()
            phase=json.loads((a.session/'state.json').read_text()).get('phase')
            if phase!='await_ground':raise RuntimeError('Supervisor must remain in await_ground')
            if time.time()-(a.session/'heartbeat').stat().st_mtime>.2:raise RuntimeError('Supervisor heartbeat stale')
            if cmd['BEAR_enable'][0]!=1 or cmd['BEAR_mode'][0]!=2:raise RuntimeError('Require existing enabled position hold')
            if (a.session/'activate').exists() or (a.session/'operator-stop').exists():raise RuntimeError('Session changed; trim stopped')
            for name,data in (('leg',leg),('sense',sense)):
                age=time.time()-float(data['time_stamp'][0])
                if not -.02<=age<=.05:raise RuntimeError('Stale '+name+' feedback')
            stamp=float(est['time_stamp'][0])
            if stamp!=previous_est:previous_est=stamp;last_est_change=now
            if now-last_est_change>.05:raise RuntimeError('Stale estimator feedback')
            contacts=[bool(sense['foot_contacts'][:2].any()),bool(sense['foot_contacts'][2:].any())]
            tilt=float(np.degrees(np.arccos(np.clip(est['body_rot_matrix'][2,2],-1,1))))
            if not all(contacts) or tilt>6:raise RuntimeError('Ground contact or upright guard')
            motor=json.loads((a.session/'motor-latest.json').read_text());fields=motor['read_registers']
            if now-motor['monotonic']>.1:raise RuntimeError('Stale raw motor feedback')
            if any(x is None or x[1]!=128 or abs(x[0][fields.index('present_iq')])>12 for x in motor['values']):raise RuntimeError('Motor status/current guard')
            actual=leg['joint_positions'];error=target-actual
            if not np.isfinite(error).all():raise RuntimeError('Nonfinite feedback')
            if np.max(abs(error))>.2 or np.max(abs(leg['joint_velocities']))>1:
                raise RuntimeError('Pose deviation or movement guard')
            new=goal.copy();new[selected]+=np.clip(.8*error[selected],-.02,.02)*dt
            new=np.clip(new,initial-.18,initial+.18)
            raw=NATIVE_DH_TO_BEAR@(new-MOTOR_TO_DH_OFFSET)
            if np.any(abs(raw[[1,2,3,4,6,7,8,9]])>2.9):raise RuntimeError('Goal angle guard')
            rows.append(dict(monotonic=now,elapsed=now-started,tilt_deg=tilt,
                actual_native=actual.tolist(),goal_native=new.tolist(),error_native=error.tolist(),applied=a.apply))
            if not a.apply:reason='dry_run_only';break
            mm.LEG_COMMAND.set({'goal_positions':new},opt='only');goal=new
            stable=(now if stable is None else stable) if np.max(abs(error))<.035 else None
            if stable is not None and now-stable>1:reason='aligned';passed=True;break
            time.sleep(.02)
    except BaseException as exc:reason=repr(exc)
    finally:
        result=dict(applied=a.apply,passed=passed,reason=reason,initial_goal=initial.tolist(),final_goal=goal.tolist(),target_native=target.tolist(),samples=rows)
        (a.session/('grounded_trim.json' if a.apply else 'grounded_trim_dry_run.json')).write_text(json.dumps(result,indent=2)+'\n')
        print(json.dumps({k:v for k,v in result.items() if k!='samples'}))
    if not passed and reason!='dry_run_only':raise SystemExit(1)


if __name__=='__main__':main()
