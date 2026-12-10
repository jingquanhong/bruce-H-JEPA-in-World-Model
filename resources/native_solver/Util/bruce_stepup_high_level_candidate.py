"""High-level planner for real-robot step-up onto a platform (bruce_stepup_hold).

Standing base_plan while trigger released; on trigger rising edge run one
BruceStepUp sequence (shift weight -> lift foot onto platform -> land ->
shift CoM up). Tilt/contact abort -> bounded supported fault hold, then supervisor stop.
"""
import os, sys, time, json
from pathlib import Path
import numpy as np
ROOT='/home/khadas/BRUCE/BRUCE-OP'
sys.path.insert(0, ROOT)
import Startups.memory_manager as MM
import Settings.BRUCE_data as RDS
from Util.bruce_stepup_hold_candidate import BruceStepUp, base_plan, center, yaw_rotation, smooth

LEG = os.environ.get('BRUCE_STEP_LEG','left').strip().lower()
H = float(os.environ.get('BRUCE_STEP_H','0.10'))
FRONT = float(os.environ.get('BRUCE_STEP_FRONT','0.16'))
ADVANCE = float(os.environ.get('BRUCE_STEP_ADVANCE','0.22'))
DEPTH = float(os.environ['BRUCE_STEP_DEPTH']) if 'BRUCE_STEP_DEPTH' in os.environ else None
CLEAR = float(os.environ.get('BRUCE_STEP_CLEAR','0.025'))
LEAN = 0.0
TILT_ABORT = float(os.environ.get('BRUCE_STEP_TILT_ABORT','12.0'))
TRIGGER = Path(os.environ.get('BRUCE_STEP_TRIGGER','/tmp/bruce-step-trigger.json'))
STATUS = TRIGGER.with_name('stepup-status.json')


def triggered():
    try:
        return bool(json.loads(TRIGGER.read_text()).get('go', False))
    except (OSError, ValueError, TypeError, KeyError):
        return False


def snap(robot):
    robot.update_robot_status()
    return dict(com=robot.p_wg, velocity=robot.v_wg, rotation=robot.R_wb,
                right_ankle=robot.p_wa_r, left_ankle=robot.p_wa_l,
                right_foot=robot.p_wf_r, left_foot=robot.p_wf_l,
                contacts=robot.foot_contacts,
                right_rotation=robot.R_wf_r, left_rotation=robot.R_wf_l,
                right_toe=robot.p_wt_r, right_heel=robot.p_wh_r,
                left_toe=robot.p_wt_l, left_heel=robot.p_wh_l)



def safe_plan(snapshot, rot):
    """Double-support neutral plan that never validates live orientation.
    Uses a caller-supplied (known-good) foot rotation so an emergency never
    crashes on yaw_rotation('Invalid heading') during a tilt."""
    import numpy as np
    return dict(mode=np.zeros(1), phase=np.zeros(1),
        com_position=np.array(snapshot['com']).copy(), com_velocity=np.zeros(3),
        body_rot_matrix=np.array(rot).copy(), body_ang_rate=np.zeros(3),
        right_foot_position=np.array(snapshot['right_ankle']).copy(),
        left_foot_position=np.array(snapshot['left_ankle']).copy(),
        right_foot_velocity=np.zeros(3), left_foot_velocity=np.zeros(3),
        right_foot_rot_matrix=np.array(rot).copy(),
        left_foot_rot_matrix=np.array(rot).copy(),
        right_foot_ang_rate=np.zeros(3), left_foot_ang_rate=np.zeros(3))

def main_loop():
    robot=RDS.BRUCE(); st=snap(robot)
    rot=yaw_rotation(st['rotation']); start=time.monotonic()
    target=np.array(st['com'],copy=True)
    seq=None; evt=0; prev=False; executed=False; last_status=0.; final_result=None
    import collections
    tilt_buf=collections.deque(maxlen=15); tilt_since=None
    MM.THREAD_STATE.set({'high_level':np.ones(1)},opt='only')
    print('STEPUP_HL_READY leg=%s h=%.3f front=%.3f adv=%.3f clear=%.3f tilt_abort=%.1f'
          %(LEG,H,FRONT,ADVANCE,CLEAR,TILT_ABORT),flush=True)
    while True:
        loop=time.monotonic()
        if robot.thread_error(): robot.stop_threading()
        st=snap(robot)
        try: rot=yaw_rotation(st['rotation'])
        except (ValueError,TypeError): pass   # keep last-good rot for emergency
        tilt_raw=float(np.rad2deg(np.arccos(float(np.clip(robot.R_wb[2,2],-1.,1.)))))
        tilt_buf.append(tilt_raw); tilt=float(np.median(tilt_buf))
        trig=triggered(); want=trig and not prev; prev=trig
        if executed and not trig: executed=False
        if seq is None and want and not executed:
            executed=True
            try:
                if DEPTH is None:
                    raise ValueError('Platform depth must be supplied before a hardware step')
                seq=BruceStepUp(st,LEG,loop,platform_h=H,front=FRONT,advance=ADVANCE,
                                lift_clearance=CLEAR,support_lean_deg=LEAN, platform_depth=DEPTH)
            except (ValueError,OSError,TypeError,KeyError) as e:
                print('STEPUP_REJECTED',str(e),flush=True)
            else:
                evt=0; final_result=None; print('STEPUP_BEGIN leg=%s'%LEG,flush=True)
        if seq is not None:
            if tilt > TILT_ABORT:
                if tilt_since is None: tilt_since = loop
            else: tilt_since = None
            abort = tilt_since is not None and loop-tilt_since > .15
            if abort and seq.stage != 'fault_hold':
                print('STEPUP_ABORT_TILT %.2f'%tilt,flush=True)
                seq._abort('tilt_limit', loop)
            plan=seq.sample(st,loop,trig)
            for ev in seq.events[evt:]:
                print('STEPUP_EVENT',ev,'tilt=%.2f'%tilt,flush=True)
            evt=len(seq.events)
            if seq.done:
                target=np.array(plan['com_position'],copy=True)
                final_result=dict(aborted=seq.aborted,success=seq.aborted is None,scope='single_foot_only')
                print('STEPUP_FINISHED aborted=%s'%str(seq.aborted),flush=True)
                seq=None
        else:
            plan=safe_plan(st,rot)
            # After a successful step-up (seq was done) we must HOLD the
            # landing CoM, not drift back toward the initial standing pose.
            # Track target with a gentle servo to absorb small estimation drift.
            err=target-np.asarray(st['com'])
            plan['com_position']=np.asarray(st['com'])+np.clip(err,-.05,.05)
            plan['com_velocity']=np.zeros(3)
        MM.PLANNER_COMMAND.set(plan)
        if loop-last_status >= .1:
            payload=dict(monotonic=loop,stage=seq.stage if seq else 'holding_balance',
                         aborted=seq.aborted if seq else None,result=final_result,
                         tilt_deg=tilt,contacts=np.asarray(st['contacts']).tolist())
            temp=STATUS.with_suffix('.new')
            temp.write_text(json.dumps(payload)); os.replace(temp,STATUS)
            last_status=loop
        rem=.002-(time.monotonic()-loop)
        if rem>0: time.sleep(rem)


if __name__=='__main__':
    RDS.BRUCE().clear_thread_state('high_level')
    try: main_loop()
    except (KeyboardInterrupt,RDS.ThreadStopException):
        MM.THREAD_STATE.set({'high_level':np.zeros(1)},opt='only')
    except Exception:
        import traceback; traceback.print_exc()
        MM.THREAD_STATE.set({'high_level':np.array([2.])},opt='only')
