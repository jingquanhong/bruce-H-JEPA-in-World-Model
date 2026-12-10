"""One supported single-foot HOLD: transfer weight, lift one foot a few cm,
hold the one-foot stance for a bounded time, then set it down and recenter.

Derived from the REAL-validated Util/quasistatic_crossstep.py state machine.
All safety guards retained: both-feet contact before start, support-load
requirement, support-contact-loss abort, nonfinite checks, bounded envelope.
This module never opens hardware or writes shared memory.

DIFFERENCE from crossstep: after swing reaches full lift, instead of moving
the swing foot sideways and touching down immediately, it HOLDS the lifted
foot in place relative to the support foot for HOLD_S seconds, then lowers.
"""
import numpy as np
from Util.quasistatic_crossstep import (validate, yaw_rotation, base_plan,
                                        center, smooth, COM_HEIGHT_M)

TRANSFER_S = 1.2
SWING_S = .35           # slower, gentler lift than crossstep (.24)
HOLD_S = 1.0            # one-foot hold duration (bounded)
LOWER_S = .35
SETTLE_S = .20
CENTER_S = .8
LIFT_M = .015           # conservative: same as validated crossstep lift


class SingleStanceHold:
    def __init__(self, snapshot, leg, now, lift=LIFT_M, hold_s=HOLD_S,
                 support_lean_deg=2., tracking_integral_gain=1.5):
        validate(snapshot)
        if leg not in ('left', 'right'):
            raise ValueError('leg must be left or right')
        if not .008 <= lift <= .02:
            raise ValueError('Lift outside supported envelope (8..20 mm)')
        if not .2 <= hold_s <= 2.0:
            raise ValueError('Hold time outside supported envelope (0.2..2.0 s)')
        if not np.isfinite(support_lean_deg) or not 0. <= support_lean_deg <= 3.:
            raise ValueError('Support lean must be 0..3 degrees')
        if not np.isfinite(tracking_integral_gain) or not 0. <= tracking_integral_gain <= 2.:
            raise ValueError('Tracking gain must be 0..2 per second')
        if not any(snapshot['contacts'][:2]) or not any(snapshot['contacts'][2:]):
            raise ValueError('Both feet must contact before single-stance')
        self.rotation = yaw_rotation(snapshot['rotation'])
        self.foot_rotations = {s: yaw_rotation(snapshot.get(s+'_rotation', self.rotation))
                               for s in ('right', 'left')}
        self.left_axis = self.rotation[:, 1]
        width = float(self.left_axis @ (np.asarray(snapshot['left_ankle']) - snapshot['right_ankle']))
        if not .10 <= width <= .17:
            raise ValueError('Initial ankle separation must be 10..17 cm')
        self.leg = leg
        self.lift = float(lift); self.hold_s = float(hold_s)
        self.lean = float(np.deg2rad(support_lean_deg)); self.roll = 0.
        self.events = []; self.done = False; self.aborted = None
        self.air_seen = False; self.stage = None
        self.contact_lost_since = None
        self.integral_gain = float(tracking_integral_gain); self.integral_offset = 0.
        self.last_sample_time = now
        self.last_com_reference = np.array(snapshot['com'], copy=True)
        self._transfer(snapshot, now)

    def _event(self, name, now, **details):
        self.events.append(dict(stage=name, time=now, **details))

    def _set_stage(self, name, now):
        self.stage = name; self.t0 = now; self.contact_lost_since = None
        self._event(name, now, leg=self.leg)

    def _support(self, snapshot, ankle=False):
        side = 'right' if self.leg == 'left' else 'left'
        return np.asarray(snapshot[side + ('_ankle' if ankle else '_foot')])

    def _contact(self, snapshot, side):
        return bool(any(snapshot['contacts'][:2] if side == 'right' else snapshot['contacts'][2:]))

    def _require_contact(self, present, now, message):
        if present:
            self.contact_lost_since = None
        elif self.contact_lost_since is None:
            self.contact_lost_since = now
        elif now - self.contact_lost_since > .1:
            raise RuntimeError(message)

    def _transfer(self, snapshot, now):
        self.start_com_offset = self.last_com_reference - self._support(snapshot)
        self.integral_offset = 0.
        forward = self.rotation[:, 0]
        self.support_com_offset = forward * float(forward @ self.start_com_offset)
        # Keep CoM over the support foot, slightly INWARD (toward the other
        # foot), never outside it. Earlier +0.012 outward caused a slow roll
        # toward the support side that reached the 8 deg abort in 0.5 s.
        support_sign = -1. if self.leg == 'left' else +1.
        self.support_com_offset += self.left_axis * (support_sign * -0.004)
        self.support_com_offset[2] = COM_HEIGHT_M
        self.roll_start = self.roll
        self.roll_target = self.lean if self.leg == 'left' else -self.lean
        self._set_stage('transfer', now)

    def _center(self, snapshot, now, reason=None):
        self.center_start_offset = self.last_com_reference - center(snapshot)
        self.center_start_roll = self.roll
        self.aborted = reason
        self._set_stage('recenter', now)

    def _tracking_offset(self, snapshot, dt, active):
        old = self.integral_offset
        if active and dt > 0.:
            goal = self._support(snapshot) + self.support_com_offset
            error = float(self.left_axis @ (goal - np.asarray(snapshot['com'])))
            self.integral_offset = float(np.clip(old + self.integral_gain*error*dt, -.02, .02))
        rate = (self.integral_offset - old)/dt if dt > 0. else 0.
        return self.left_axis*self.integral_offset, self.left_axis*rate

    def sample(self, snapshot, now, continue_hold=True):
        validate(snapshot)
        dt = float(np.clip(now - self.last_sample_time, 0., .02))
        self.last_sample_time = now
        plan = base_plan(snapshot, self.rotation)
        elapsed = max(0., now - self.t0)
        roll_rate = 0.
        if self.stage == 'transfer':
            if not continue_hold:
                self._center(snapshot, now, 'operator_requested_balance')
                return self.sample(snapshot, now, False)
            self._require_contact(bool(any(snapshot['contacts'])), now,
                                  'Both feet lost contact during weight transfer')
            s, ds = smooth(elapsed/TRANSFER_S)
            self.roll = (1.-s)*self.roll_start + s*self.roll_target
            roll_rate = ds/TRANSFER_S*(self.roll_target-self.roll_start)
            offset = (1.-s)*self.start_com_offset + s*self.support_com_offset
            plan['com_position'] = self._support(snapshot) + offset
            plan['com_velocity'] = ds/TRANSFER_S*(self.support_com_offset-self.start_com_offset)
            corr, corr_rate = self._tracking_offset(snapshot, dt, elapsed >= .8*TRANSFER_S)
            plan['com_position'] += corr; plan['com_velocity'] += corr_rate
            error = np.asarray(snapshot['com']) - (self._support(snapshot)+self.support_com_offset)
            ready = (abs(float(self.left_axis @ error)) < .010
                     and np.linalg.norm(np.asarray(snapshot['velocity'])[:2]) < .03
                     and self._contact(snapshot, 'right' if self.leg == 'left' else 'left'))
            if elapsed >= TRANSFER_S and ready:
                self.swing_offset = np.asarray(snapshot[self.leg+'_ankle']) - self._support(snapshot, True)
                self.air_seen = False
                self._set_stage('lift', now)
                self._event('lift_start', now, relative=self.swing_offset.tolist())
            elif elapsed > TRANSFER_S + .7:
                self._center(snapshot, now, 'weight_transfer_not_reached')

        elif self.stage == 'lift':
            support_side = 'right' if self.leg == 'left' else 'left'
            self._require_contact(self._contact(snapshot, support_side), now,
                                  'Support foot lost contact during lift')
            plan['mode'][:] = 1; plan['phase'][:] = 1 if support_side == 'right' else 2
            plan['com_position'] = self._support(snapshot) + self.support_com_offset
            corr, corr_rate = self._tracking_offset(snapshot, dt, True)
            plan['com_position'] += corr; plan['com_velocity'] += corr_rate
            u = float(np.clip(elapsed/SWING_S, 0., 1.))
            s, ds = smooth(u)
            rel = self.swing_offset.copy()
            # FIX: monotonic smooth rise 0 -> lift (NOT the crossstep parabola
            # which returns to 0 at u=1). Ends exactly at lift for seamless hold.
            rel[2] += self.lift*s
            vel_z = self.lift*ds/SWING_S
            plan[self.leg+'_foot_position'] = self._support(snapshot, True) + rel
            plan[self.leg+'_foot_velocity'] = np.array([0., 0., vel_z])
            if not self._contact(snapshot, self.leg):
                self.air_seen = True
            if elapsed >= SWING_S and (self.air_seen or u >= 1.):
                self.air_seen = True
                self._set_stage('hold', now)
                self._event('hold_start', now, lifted_m=float(rel[2]))

        elif self.stage == 'hold':
            support_side = 'right' if self.leg == 'left' else 'left'
            self._require_contact(self._contact(snapshot, support_side), now,
                                  'Support foot lost contact during single-stance hold')
            plan['mode'][:] = 1; plan['phase'][:] = 1 if support_side == 'right' else 2
            plan['com_position'] = self._support(snapshot) + self.support_com_offset
            corr, corr_rate = self._tracking_offset(snapshot, dt, True)
            plan['com_position'] += corr; plan['com_velocity'] += corr_rate
            rel = self.swing_offset.copy(); rel[2] += self.lift
            plan[self.leg+'_foot_position'] = self._support(snapshot, True) + rel
            plan[self.leg+'_foot_velocity'] = np.zeros(3)
            if not continue_hold or elapsed >= self.hold_s:
                self._set_stage('lower', now)
                self._event('hold_end', now, held_s=elapsed)

        elif self.stage == 'lower':
            support_side = 'right' if self.leg == 'left' else 'left'
            self._require_contact(self._contact(snapshot, support_side), now,
                                  'Support foot lost contact during lowering')
            plan['mode'][:] = 1; plan['phase'][:] = 1 if support_side == 'right' else 2
            plan['com_position'] = self._support(snapshot) + self.support_com_offset
            corr, corr_rate = self._tracking_offset(snapshot, dt, True)
            plan['com_position'] += corr; plan['com_velocity'] += corr_rate
            u = float(np.clip(elapsed/LOWER_S, 0., 1.))
            s, ds = smooth(u)
            rel = self.swing_offset.copy(); rel[2] += self.lift*(1.-s)
            plan[self.leg+'_foot_position'] = self._support(snapshot, True) + rel
            plan[self.leg+'_foot_velocity'] = np.array([0., 0., -self.lift*ds/LOWER_S])
            if self._contact(snapshot, self.leg) or elapsed >= LOWER_S:
                self._set_stage('settle', now)

        elif self.stage == 'settle':
            plan['com_position'] = self._support(snapshot) + self.support_com_offset
            corr, corr_rate = self._tracking_offset(snapshot, dt, True)
            plan['com_position'] += corr; plan['com_velocity'] += corr_rate
            support_side = 'right' if self.leg == 'left' else 'left'
            self._require_contact(self._contact(snapshot, support_side), now,
                                  'Loaded support foot lost contact during settling')
            if elapsed >= SETTLE_S:
                self._center(snapshot, now)

        elif self.stage == 'recenter':
            s, ds = smooth(elapsed/CENTER_S)
            self.roll = (1.-s)*self.center_start_roll
            roll_rate = -ds/CENTER_S*self.center_start_roll
            plan['com_position'] = center(snapshot) + (1.-s)*self.center_start_offset
            plan['com_velocity'] = -ds/CENTER_S*self.center_start_offset
            if elapsed >= CENTER_S:
                self.done = True; self._set_stage('done', now)

        elif self.stage == 'done':
            self.roll = 0.
            plan['com_position'] = center(snapshot)
        else:
            raise RuntimeError('Unknown single-stance stage')

        if not all(np.isfinite(v).all() for v in plan.values()):
            raise RuntimeError('Nonfinite single-stance reference')
        for side in ('right', 'left'):
            plan[side+'_foot_rot_matrix'] = self.foot_rotations[side].copy()
        c, s = np.cos(self.roll), np.sin(self.roll)
        plan['body_rot_matrix'] = self.rotation @ np.array([[1.,0.,0.],[0.,c,-s],[0.,s,c]])
        plan['body_ang_rate'] = np.array([roll_rate, 0., 0.])
        self.last_com_reference = plan['com_position'].copy()
        return plan
