 
"""High-level planner for real-robot step-up onto a platform (bruce_stepup_hold).

Standing base_plan while trigger released; on trigger rising edge run one
BruceStepUp sequence (shift weight -> lift foot onto platform -> land ->
shift CoM up). Tilt/contact abort -> immediate double-support emergency land.
"""
import os, sys, time, json
from pathlib import Path
import numpy as np
ROOT='/home/khadas/BRUCE/BRUCE-OP'
sys.path.insert(0, ROOT)
import Startups.memory_manager as MM
import Settings.BRUCE_data as RDS
from bruce_double_stepup import BruceDoubleStepUp, base_plan, center, yaw_rotation, smooth

LEG = os.environ.get('BRUCE_STEP_LEG','left').strip().lower()
H = float(os.environ.get('BRUCE_STEP_H','0.10'))
FRONT = float(os.environ.get('BRUCE_STEP_FRONT','0.16'))
ADVANCE = float(os.environ.get('BRUCE_STEP_ADVANCE','0.16'))
CLEAR = float(os.environ.get('BRUCE_STEP_CLEAR','0.025'))
LEAN = float(os.environ.get('BRUCE_STEP_LEAN','1.0'))
TILT_ABORT = float(os.environ.get('BRUCE_STEP_TILT_ABORT','12.0'))
TRIGGER = Path(os.environ.get('BRUCE_STEP_TRIGGER','/tmp/bruce-dstep-trigger.json'))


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
                right_rotation=robot.R_wf_r, left_rotation=robot.R_wf_l)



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
    target=center(st); initial=np.array(st['com'],copy=True)
    seq=None; evt=0; prev=False; executed=False
    import collections
    tilt_buf=collections.deque(maxlen=15)   # ~30 ms median filter
    abort_hold=0.0
    MM.THREAD_STATE.set({'high_level':np.ones(1)},opt='only')
    print('DSTEP_HL_READY leg=%s h=%.3f front=%.3f adv=%.3f clear=%.3f tilt_abort=%.1f'
          %(LEG,H,FRONT,ADVANCE,CLEAR,TILT_ABORT),flush=True)
    while True:
        loop=time.monotonic()
        if robot.thread_error(): robot.stop_threading()
        st=snap(robot)
        try: rot=yaw_rotation(st['rotation'])
        except (ValueError,TypeError): pass   # keep last-good rot for emergency
        tilt_raw=float(np.rad2deg(np.arccos(float(np.clip(robot.R_wb[2,2],-1.,1.)))))
        tilt_buf.append(tilt_raw)
        tilt=float(np.median(tilt_buf))   # reject single-frame estimation spikes
        trig=triggered(); want=trig and not prev; prev=trig
        if executed and not trig: executed=False
        if seq is None and want and not executed:
            executed=True
            try:
                seq=BruceDoubleStepUp(st,LEG,loop,platform_h=H,front=FRONT,advance=ADVANCE,
                                lift_clearance=CLEAR,support_lean_deg=LEAN)
            except (ValueError,OSError,TypeError,KeyError) as e:
                print('DSTEP_REJECTED',str(e),flush=True)
            else:
                evt=0; print('DSTEP_BEGIN leg=%s'%LEG,flush=True)
        if seq is not None:
            if tilt > TILT_ABORT: abort_hold += .002
            else: abort_hold = 0.0
            abort = abort_hold > .15
            if abort:
                print('DSTEP_ABORT_TILT filt=%.2f raw=%.2f -> GENTLE_HOLD'%(tilt,tilt_raw),flush=True)
                leg=getattr(seq,'swing_now',seq.leg); seq=None
                plan=safe_plan(st,rot)
                key=leg+'_foot_position'
                # keep the swing foot exactly where it currently is (do NOT
                # force its z down to the support foot: that shoved the robot
                # off the ground into a 18-deg airborne tilt).
                plan[key]=np.array(st[leg+'_ankle']).copy()
                # hold CoM where it is, do not yank to center
                plan['com_position']=np.array(st['com']).copy()
                plan['com_velocity']=np.zeros(3)
                target=np.array(st['com'],copy=True)
            else:
                plan=seq.sample(st,loop,trig)
                for ev in seq.events[evt:]:
                    print('DSTEP_EVENT',ev,'tilt=%.2f'%tilt,flush=True)
                evt=len(seq.events)
                if seq.done:
                    target=np.array(plan['com_position'],copy=True)
                    print('DSTEP_FINISHED aborted=%s'%str(seq.aborted),flush=True)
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

