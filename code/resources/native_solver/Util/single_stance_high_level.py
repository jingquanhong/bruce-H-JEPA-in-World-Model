"""Custom high-level planner: one bounded single-foot hold, then return to stand.

Drop-in replacement for the running high_level worker. Sits in standing
base_plan while USER_COMMAND mode==0; on mode==1 starts a SingleStanceHold
(configured by env vars), and while mode==1 continues the hold. Releasing
mode to 0 (or an aborted guard) lowers the foot and recenters. Afterwards it
keeps serving standing plans so the supervisor/guard sees a live planner.
"""
import os, sys, time, json
from pathlib import Path
import numpy as np
ROOT = '/home/khadas/BRUCE/BRUCE-OP'
sys.path.insert(0, ROOT)
sys.path.insert(0, '/home/khadas/BRUCE/diagnostics/single-stance-20261120')
import Startups.memory_manager as MM
import Settings.BRUCE_data as RDS
from single_stance_hold import SingleStanceHold, base_plan, center, yaw_rotation, smooth

LEG = os.environ.get('BRUCE_STANCE_LEG', 'left').strip().lower()
HOLD_S = float(os.environ.get('BRUCE_STANCE_HOLD_S', '1.0'))
LIFT_M = float(os.environ.get('BRUCE_STANCE_LIFT_M', '0.015'))
LEAN_DEG = float(os.environ.get('BRUCE_STANCE_LEAN_DEG', '2.0'))
TILT_ABORT_DEG = float(os.environ.get('BRUCE_STANCE_TILT_ABORT_DEG', '8.0'))
# Independent trigger file (the supervisor rewrites USER_COMMAND every 10 ms,
# so we must not rely on USER_COMMAND.mode). Present with {"go":true} => hold.
TRIGGER = Path(os.environ.get('BRUCE_STANCE_TRIGGER', '/tmp/stance-trigger.json'))


def triggered():
    try:
        return bool(json.loads(TRIGGER.read_text()).get('go', False))
    except (OSError, ValueError, TypeError, KeyError):
        return False


def snapshot(robot):
    robot.update_robot_status()
    return dict(com=robot.p_wg, velocity=robot.v_wg, rotation=robot.R_wb,
                right_ankle=robot.p_wa_r, left_ankle=robot.p_wa_l,
                right_foot=robot.p_wf_r, left_foot=robot.p_wf_l,
                contacts=robot.foot_contacts,
                right_rotation=robot.R_wf_r, left_rotation=robot.R_wf_l)


def main_loop():
    robot = RDS.BRUCE()
    state = snapshot(robot)
    rotation = yaw_rotation(state['rotation'])
    start = time.monotonic()
    target = center(state)
    initial = np.array(state['com'], copy=True)
    sequence = None
    event_index = 0
    prev_trigger = False       # edge detection: trigger only on false->true
    executed = False           # one hold per trigger press
    MM.THREAD_STATE.set({'high_level': np.ones(1)}, opt='only')
    print('SINGLE_STANCE_HL_READY leg=%s hold=%.2fs lift=%.3fm lean=%.1fdeg tilt_abort=%.1fdeg'
          % (LEG, HOLD_S, LIFT_M, LEAN_DEG, TILT_ABORT_DEG), flush=True)
    while True:
        loop = time.monotonic()
        if robot.thread_error():
            robot.stop_threading()
        state = snapshot(robot)
        tilt_deg = float(np.rad2deg(np.arccos(float(np.clip(robot.R_wb[2, 2], -1., 1.)))))
        trig = triggered()
        want = trig and not prev_trigger     # rising edge only
        prev_trigger = trig
        if executed and not trig:
            executed = False                 # re-arm after operator releases trigger
        if sequence is None and want and not executed:
            executed = True
            try:
                sequence = SingleStanceHold(state, LEG, loop, lift=LIFT_M, hold_s=HOLD_S,
                                            support_lean_deg=LEAN_DEG)
            except (ValueError, OSError, TypeError, KeyError) as error:
                print('SINGLE_STANCE_REJECTED', str(error), flush=True)
            else:
                event_index = 0
                print('SINGLE_STANCE_BEGIN leg=%s' % LEG, flush=True)
        if sequence is not None:
            abort = tilt_deg > TILT_ABORT_DEG
            if abort:
                # EMERGENCY: leave single support immediately. Drop swing foot
                # to ground and switch to double-support balance; do NOT let
                # the single-support state machine lower slowly (that kept
                # phase=1 and let tilt run away to 19 deg).
                print('SINGLE_STANCE_ABORT_TILT %.2f -> EMERGENCY_LAND' % tilt_deg, flush=True)
                seq_leg = sequence.leg
                sequence = None
                plan = base_plan(state, rotation)
                sw = seq_leg + '_foot_position'
                sw_target = np.array(state[seq_leg + "_foot"], copy=True)
                sw_target[2] = np.array(state['right_foot' if seq_leg=='left' else 'left_foot'])[2]
                plan[sw] = sw_target
                plan['com_position'] = center(state)
                plan['com_velocity'] = np.zeros(3)
                target = np.array(center(state), copy=True)
                executed = True
            else:
                plan = sequence.sample(state, loop, trig)
                for event in sequence.events[event_index:]:
                    print('SINGLE_STANCE_EVENT', event, 'tilt=%.2f' % tilt_deg, flush=True)
                event_index = len(sequence.events)
                if sequence.done:
                    target = np.array(plan['com_position'], copy=True)
                    print('SINGLE_STANCE_FINISHED aborted=%s' % str(sequence.aborted), flush=True)
                    sequence = None
        else:
            plan = base_plan(state, rotation)
            s, ds = smooth((loop - start) / .8)
            plan['com_position'] = (1. - s) * initial + s * target
            plan['com_velocity'] = ds / .8 * (target - initial)
        MM.PLANNER_COMMAND.set(plan)
        remain = .002 - (time.monotonic() - loop)
        if remain > 0:
            time.sleep(remain)


if __name__ == '__main__':
    RDS.BRUCE().clear_thread_state('high_level')
    try:
        main_loop()
    except (KeyboardInterrupt, RDS.ThreadStopException):
        MM.THREAD_STATE.set({'high_level': np.zeros(1)}, opt='only')
    except Exception:
        import traceback
        traceback.print_exc()
        MM.THREAD_STATE.set({'high_level': np.array([2.])}, opt='only')
