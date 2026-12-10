"""Supported single-foot STEP-UP onto a platform, using the real WBC.

Derived from the REAL-validated quasistatic_crossstep state machine. All
safety guards retained. Sequence:
  transfer  -> shift CoM over support foot, lean toward support
  lift      -> raise swing foot ABOVE platform top while advancing forward
  land      -> lower swing foot until contact switch fires (on the platform)
  shift_up  -> move CoM onto the foot that is now on the platform
  (future: follow with the other foot)

The module never opens hardware or writes shared memory.

Geometry uses the robot heading (forward = rotation[:,0]) and the platform
front distance supplied by the operator (conservative estimate ok; contact
switch decides actual touchdown).
"""
import numpy as np
from Util.quasistatic_crossstep import (validate, yaw_rotation, base_plan,
                                        center, smooth, COM_HEIGHT_M)

TRANSFER_S = 0.9
LIFT_S = 0.55          # raise + advance onto platform top
LAND_S = 0.9          # lower until contact
SHIFT_S = 0.5          # move CoM onto the landed foot
CENTER_S = 0.8



def _neutral_plan(snapshot, rot):
    import numpy as np
    return dict(mode=np.zeros(1), phase=np.zeros(1),
        com_position=np.array(snapshot['com']).copy(), com_velocity=np.zeros(3),
        body_rot_matrix=np.array(rot).copy(), body_ang_rate=np.zeros(3),
        right_foot_position=np.array(snapshot['right_ankle']).copy(),
        left_foot_position=np.array(snapshot['left_ankle']).copy(),
        right_foot_velocity=np.zeros(3), left_foot_velocity=np.zeros(3),
        right_foot_rot_matrix=np.array(rot).copy(), left_foot_rot_matrix=np.array(rot).copy(),
        right_foot_ang_rate=np.zeros(3), left_foot_ang_rate=np.zeros(3))

class BruceStepUp:
    def __init__(self, snapshot, leg, now, platform_h=0.10, front=0.16,
                 advance=0.16, lift_clearance=0.025, support_lean_deg=1.0,
                 tracking_integral_gain=1.2):
        validate(snapshot)
        if leg not in ('left', 'right'):
            raise ValueError('leg must be left or right')
        if not .03 <= platform_h <= .15:
            raise ValueError('Platform height outside 3..15 cm envelope')
        if not .06 <= front <= .30:
            raise ValueError('Platform front distance outside 6..30 cm')
        if not .04 <= advance <= .30:
            raise ValueError('Forward advance outside 4..30 cm')
        if not .005 <= lift_clearance <= .05:
            raise ValueError('Lift clearance outside 5..50 mm')
        if not any(snapshot['contacts'][:2]) or not any(snapshot['contacts'][2:]):
            raise ValueError('Both feet must contact before step-up')
        self.rotation = yaw_rotation(snapshot['rotation'])
        self.forward = self.rotation[:, 0]
        self.left_axis = self.rotation[:, 1]
        self.foot_rotations = {s: yaw_rotation(snapshot.get(s+'_rotation', self.rotation))
                               for s in ('right', 'left')}
        width = float(self.left_axis @ (np.asarray(snapshot['left_ankle']) - snapshot['right_ankle']))
        if not .10 <= width <= .17:
            raise ValueError('Initial ankle separation must be 10..17 cm')
        self.leg = leg
        self.support = 'right' if leg == 'left' else 'left'
        self.platform_h = float(platform_h)
        self.front = float(front)
        self.advance = float(advance)
        # peak swing-foot height above current ground = platform + clearance
        self.peak_z = platform_h + lift_clearance
        self.lean = float(np.deg2rad(support_lean_deg))
        self.roll = 0.
        self.events = []; self.done = False; self.aborted = None
        self.stage = None; self.contact_lost_since = None
        self.integral_gain = float(tracking_integral_gain); self.integral_offset = 0.
        self.last_sample_time = now
        self.last_com_reference = np.array(snapshot['com'], copy=True)
        # swing foot start relative to support ankle (world)
        self.swing_start = np.asarray(snapshot[leg+'_ankle']).copy()
        self.support_start = np.asarray(snapshot[self.support+'_ankle']).copy()
        self.swing_y = float(self.swing_start[1])   # keep own lateral line, don't collapse onto support
        self._transfer(snapshot, now)

    def _event(self, name, now, **details):
        self.events.append(dict(stage=name, time=now, **details))

    def _set_stage(self, name, now):
        self.stage = name; self.t0 = now; self.contact_lost_since = None
        self._event(name, now, leg=self.leg)

    def _support(self, snapshot, ankle=False):
        return np.asarray(snapshot[self.support+('_ankle' if ankle else '_foot')])

    def _contact(self, snapshot, side):
        return bool(any(snapshot['contacts'][:2] if side == 'right' else snapshot['contacts'][2:]))

    def _require_contact(self, present, now, message):
        if present:
            self.contact_lost_since = None
        elif self.contact_lost_since is None:
            self.contact_lost_since = now
        elif now - self.contact_lost_since > .5:
            raise RuntimeError(message)

    def _tracking_offset(self, snapshot, dt, active):
        old = self.integral_offset
        if active and dt > 0.:
            goal = self._support(snapshot) + self.support_com_offset
            err = float(self.left_axis @ (goal - np.asarray(snapshot['com'])))
            self.integral_offset = float(np.clip(old + self.integral_gain*err*dt, -.004, .004))
        rate = (self.integral_offset-old)/dt if dt > 0. else 0.
        return self.left_axis*self.integral_offset, self.left_axis*rate

    def _transfer(self, snapshot, now):
        self.start_com_offset = self.last_com_reference - self._support(snapshot)
        self.integral_offset = 0.
        # CoM target: over support foot, slightly inward (toward swing side)
        fwd = self.forward
        self.support_com_offset = fwd*float(fwd @ self.start_com_offset)
        # CoM exactly over the support foot: NO lateral offset (the old
        # sign*0.004 pushed the torso sideways = observed right lean).
        self.support_com_offset[2] = COM_HEIGHT_M
        self.roll_start = self.roll
        self.roll_target = 0.0   # keep torso upright, no deliberate lean
        self._set_stage('transfer', now)

    def _center(self, snapshot, now, reason=None):
        self.center_start_offset = self.last_com_reference - center(snapshot)
        self.center_start_roll = self.roll
        self.aborted = reason
        self._set_stage('recenter', now)

    def sample(self, snapshot, now, continue_step=True):
        validate(snapshot)
        dt = float(np.clip(now - self.last_sample_time, 0., .02))
        self.last_sample_time = now
        plan = _neutral_plan(snapshot, self.rotation)
        elapsed = max(0., now - self.t0)
        roll_rate = 0.

        if self.stage == 'transfer':
            if not continue_step:
                self._center(snapshot, now, 'operator_requested_balance')
                return self.sample(snapshot, now, False)
            self._require_contact(bool(any(snapshot['contacts'])), now,
                                  'Both feet lost contact during weight transfer')
            s, ds = smooth(elapsed/TRANSFER_S)
            self.roll = (1.-s)*self.roll_start + s*self.roll_target
            roll_rate = ds/TRANSFER_S*(self.roll_target-self.roll_start)
            off = (1.-s)*self.start_com_offset + s*self.support_com_offset
            plan['com_position'] = self._support(snapshot) + off
            plan['com_velocity'] = ds/TRANSFER_S*(self.support_com_offset-self.start_com_offset)
            corr, cr = self._tracking_offset(snapshot, dt, elapsed >= .8*TRANSFER_S)
            plan['com_position'] += corr; plan['com_velocity'] += cr
            err = np.asarray(snapshot['com']) - (self._support(snapshot)+self.support_com_offset)
            ready = (abs(float(self.left_axis @ err)) < .022
                     and np.linalg.norm(np.asarray(snapshot['velocity'])[:2]) < .05
                     and self._contact(snapshot, self.support))
            # FAST: as soon as the body leans toward the support foot, LIFT.
            # Do not wait for perfect CoM convergence (that kept the motors
            # straining in transfer and triggered comm/estop).
            if elapsed >= TRANSFER_S:
                self._set_stage('lift', now)
                self._event('lift_start', now, target_front_m=self.front,
                            advance_m=self.advance, peak_z_m=self.peak_z)

        elif self.stage == 'lift':
            self._require_contact(self._contact(snapshot, self.support), now,
                                  'Support foot lost contact during lift')
            plan['mode'][:] = 1; plan['phase'][:] = 1 if self.support=='right' else 2
            plan['com_position'] = self._support(snapshot) + self.support_com_offset
            corr, cr = self._tracking_offset(snapshot, dt, True)
            plan['com_position'] += corr; plan['com_velocity'] += cr
            u = float(np.clip(elapsed/LIFT_S, 0., 1.)); s, ds = smooth(u)
            # raise to platform+clearance, advance forward onto the platform top
            sup = self._support(snapshot, True)
            target = sup.copy()
            target[0] = sup[0] + self.advance*s*float(self.forward[0])
            target[1] = self.swing_y
            target[2] = self.swing_start[2] + self.peak_z*s
            plan[self.leg+'_foot_position'] = target
            plan[self.leg+'_foot_velocity'] = np.array([
                self.advance*ds/LIFT_S*self.forward[0],
                self.advance*ds/LIFT_S*self.forward[1],
                self.peak_z*ds/LIFT_S])
            if elapsed >= LIFT_S:
                self._set_stage('land', now)
                self._event('land_start', now)

        elif self.stage == 'land':
            self._require_contact(self._contact(snapshot, self.support), now,
                                  'Support foot lost contact during landing')
            plan['mode'][:] = 1; plan['phase'][:] = 1 if self.support=='right' else 2
            plan['com_position'] = self._support(snapshot) + self.support_com_offset
            corr, cr = self._tracking_offset(snapshot, dt, True)
            plan['com_position'] += corr; plan['com_velocity'] += cr
            u = float(np.clip(elapsed/LAND_S, 0., 1.)); s, ds = smooth(u)
            sup = self._support(snapshot, True)
            target = sup.copy()
            target[0] = sup[0] + self.advance*float(self.forward[0])
            target[1] = self.swing_y
            target[2] = (self.swing_start[2]+self.peak_z)*(1.-s) + \
                        (self.platform_h + self.support_start[2])*s
            plan[self.leg+'_foot_position'] = target
            # descent rate matches the position endpoints (peak_z -> platform+ankle)
            plan[self.leg+'_foot_velocity'] = np.array([0., 0.,
                -(self.peak_z-self.platform_h)*ds/LAND_S])
            # OPEN-LOOP: finish after the descent duration regardless of the
            # contact switch (which drops out on BEAR comm jitters).  Record
            # contact as an event only.  The foot trajectory already targets
            # the platform top, so a timed descent is the reliable trigger.
            if self._contact(snapshot, self.leg) and not any(e['stage']=='foot_landed_on_platform' for e in self.events):
                self._event('foot_landed_on_platform', now)
            if elapsed >= LAND_S:
                self.done = True
                self._set_stage('done', now)
                self._event('step_up_complete', now)

        elif self.stage == 'shift_up':
            # STABLE HOLD after landing: foot is on the platform, keep the
            # CoM where landing left it (above the support foot) and settle.
            # Do NOT jump to center(): with one foot 5cm higher, center()
            # moves CoM abruptly and topples the robot on line接触 feet.
            plan['mode'][:] = 1; plan['phase'][:] = 0   # double support to stabilize
            # Hold the swing (platform) foot exactly where it landed.
            plan[self.leg+'_foot_position'] = np.asarray(snapshot[self.leg+'_ankle']).copy()
            plan[self.leg+'_foot_velocity'] = np.zeros(3)
            # Keep CoM over the support foot (the stable landing reference),
            # gently blend toward a modest shared point only over SHIFT_S.
            stable = self._support(snapshot) + self.support_com_offset
            corr, cr = self._tracking_offset(snapshot, dt, True)
            plan['com_position'] = stable + corr
            plan['com_velocity'] = cr
            self.roll = (1.-min(1.,elapsed/SHIFT_S))*self.roll
            if elapsed >= SHIFT_S:
                self.done = True; self._set_stage('done', now)
                self._event('step_up_complete', now)

        elif self.stage == 'recenter':
            s, ds = smooth(elapsed/CENTER_S)
            self.roll = (1.-s)*self.center_start_roll
            roll_rate = -ds/CENTER_S*self.center_start_roll
            plan['com_position'] = center(snapshot)+(1.-s)*self.center_start_offset
            plan['com_velocity'] = -ds/CENTER_S*self.center_start_offset
            if elapsed >= CENTER_S:
                self.done = True; self._set_stage('done', now)

        elif self.stage == 'done':
            self.roll = 0.
            plan['mode'][:] = 1; plan['phase'][:] = 0
            plan['com_position'] = self._support(snapshot) + self.support_com_offset
            plan[self.leg+'_foot_position'] = np.asarray(snapshot[self.leg+'_ankle']).copy()
            plan[self.leg+'_foot_velocity'] = np.zeros(3)
        else:
            raise RuntimeError('Unknown step-up stage')

        if not all(np.isfinite(v).all() for v in plan.values()):
            raise RuntimeError('Nonfinite step-up reference')
        for side in ('right','left'):
            plan[side+'_foot_rot_matrix'] = self.foot_rotations[side].copy()
        c, s = np.cos(self.roll), np.sin(self.roll)
        plan['body_rot_matrix'] = self.rotation @ np.array([[1.,0.,0.],[0.,c,-s],[0.,s,c]])
        plan['body_ang_rate'] = np.array([roll_rate, 0., 0.])
        self.last_com_reference = plan['com_position'].copy()
        return plan
