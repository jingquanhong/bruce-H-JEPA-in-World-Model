"""Two-foot sequential step-up onto a platform, using the real BRUCE WBC.

Sequence (the physically stable way to get onto a step):
  transfer1 : shift CoM over support (ground) foot
  lift1     : raise swing foot above platform top + advance forward
  land1     : lower swing foot onto the platform (foot 1 now up)
  transfer2 : shift CoM quickly onto the platform foot (so the other can lift)
  lift2     : raise the other (ground) foot to platform height + advance
  land2     : lower it onto the platform -> BOTH feet on platform, level
  done      : hold level double support (stable end state)

The whole point: after the first foot lands we do NOT linger in the
one-foot-up/one-foot-down stance (line-contact feet have ~0 lateral margin
there).  We immediately bring the second foot up to reach level support.
Derived from the real-validated quasistatic_crossstep state machine.
This module never opens hardware or writes shared memory.
"""
import numpy as np
from Util.quasistatic_crossstep import (validate, yaw_rotation, base_plan,
                                        center, smooth, COM_HEIGHT_M)

TRANSFER1_S = 0.7
LIFT_S     = 0.5
LAND_S     = 0.9
TRANSFER2_S = 0.28     # quick: minimise time on single support at step edge
SETTLE_S   = 0.6


class BruceDoubleStepUp:
    def __init__(self, snapshot, leg, now, platform_h=0.05, front=0.16,
                 advance=0.16, lift_clearance=0.025, support_lean_deg=1.0,
                 tracking_integral_gain=1.2):
        validate(snapshot)
        if leg not in ('left','right'):
            raise ValueError('leg must be left or right')
        if not .03 <= platform_h <= .15:
            raise ValueError('Platform height outside 3..15 cm envelope')
        if not .06 <= front <= .30:
            raise ValueError('Front distance outside 6..30 cm')
        if not .04 <= advance <= .30:
            raise ValueError('Advance outside 4..30 cm')
        if not any(snapshot['contacts'][:2]) or not any(snapshot['contacts'][2:]):
            raise ValueError('Both feet must contact before step-up')
        self.rotation = yaw_rotation(snapshot['rotation'])
        self.forward = self.rotation[:, 0]
        self.left_axis = self.rotation[:, 1]
        self.foot_rotations = {s: yaw_rotation(snapshot.get(s+'_rotation', self.rotation))
                               for s in ('right','left')}
        width = float(self.left_axis @ (np.asarray(snapshot['left_ankle']) - np.asarray(snapshot['right_ankle'])))
        if not .10 <= width <= .17:
            raise ValueError('Initial ankle separation must be 10..17 cm')
        self.first = leg
        self.leg = leg   # alias for high_level abort branch
        self.second = 'right' if leg == 'left' else 'left'
        # lateral (y) position each foot keeps: do NOT collapse the swing foot
        # onto the support foot's y.  When foot1 steps up it stays on its own
        # side of the body; foot2 lands beside it at the SAME y as foot1's
        # landing spot (level double support on the platform).
        self.first_y = float(np.asarray(snapshot[self.first+'_ankle'])[1])
        self.second_y = float(np.asarray(snapshot[self.second+'_ankle'])[1])
        self.step_y = None  # set per swing foot in lift/land
        self.platform_h = float(platform_h)
        self.advance = float(advance)
        self.lift_clearance = float(lift_clearance)
        self.peak_z = platform_h + lift_clearance
        self.lean = float(np.deg2rad(support_lean_deg))
        self.roll = 0.
        self.events = []; self.done = False; self.aborted = None
        self.stage = None; self.contact_lost_since = None
        self.integral_gain = float(tracking_integral_gain); self.integral_offset = 0.
        self.last_sample_time = now
        self.last_com_reference = np.array(snapshot['com'], copy=True)
        # start positions of both feet (relative to their support at the time)
        self.first_start = np.asarray(snapshot[self.first+'_ankle']).copy()
        self.second_start = np.asarray(snapshot[self.second+'_ankle']).copy()
        # landing spot of first foot (world) computed at lift1 start
        self.first_land = None
        self._set_support(self.second)   # first step: support = other foot (on ground)
        self._transfer(snapshot, now, TRANSFER1_S, 'transfer1')
        self.roll_target = self.lean if self.first=='left' else -self.lean

    def _set_support(self, side):
        self.support = side

    def _event(self, name, now, **details):
        self.events.append(dict(stage=name, time=now, **details))

    def _set_stage(self, name, now):
        self.stage = name; self.t0 = now; self.contact_lost_since = None
        self._event(name, now)

    def _support_foot(self, snapshot, ankle=False):
        return np.asarray(snapshot[self.support+('_ankle' if ankle else '_foot')])

    def _contact(self, snapshot, side):
        return bool(any(snapshot['contacts'][:2] if side=='right' else snapshot['contacts'][2:]))

    def _require_contact(self, present, now, message):
        if present:
            self.contact_lost_since = None
        elif self.contact_lost_since is None:
            self.contact_lost_since = now
        elif now - self.contact_lost_since > .6:
            raise RuntimeError(message)

    def _tracking_offset(self, snapshot, dt, active):
        old = self.integral_offset
        if active and dt > 0.:
            goal = self._support_foot(snapshot) + self.support_com_offset
            err = float(self.left_axis @ (goal - np.asarray(snapshot['com'])))
            self.integral_offset = float(np.clip(old + self.integral_gain*err*dt, -.02, .02))
        rate = (self.integral_offset-old)/dt if dt > 0. else 0.
        return self.left_axis*self.integral_offset, self.left_axis*rate

    def _transfer(self, snapshot, now, duration, name):
        self.transfer_duration = duration
        self.start_com_offset = self.last_com_reference - self._support_foot(snapshot)
        self.integral_offset = 0.
        fwd = self.forward
        self.support_com_offset = fwd*float(fwd @ self.start_com_offset)
        # lean CoM slightly toward the platform side (toward the swinging foot)
        sign = -1. if self.support=='left' else +1.
        self.support_com_offset += self.left_axis*(sign*0.004)
        self.support_com_offset[2] = COM_HEIGHT_M
        self.roll_start = self.roll
        self.roll_target = 0.   # keep torso near upright through the maneuver
        self._set_stage(name, now)

    def _center(self, snapshot, now, reason=None):
        self.center_start_offset = self.last_com_reference - center(snapshot)
        self.center_start_roll = self.roll
        self.aborted = reason
        self._set_stage('recenter', now)

    def sample(self, snapshot, now, continue_step=True):
        validate(snapshot)
        dt = float(np.clip(now - self.last_sample_time, 0., .02))
        self.last_sample_time = now
        plan = base_plan(snapshot, self.rotation)
        elapsed = max(0., now - self.t0)
        roll_rate = 0.
        st = self.stage

        if st in ('transfer1','transfer2'):
            if not continue_step:
                self._center(snapshot, now, 'operator_requested_balance')
                return self.sample(snapshot, now, False)
            self._require_contact(bool(any(snapshot['contacts'])), now,
                                  'Both feet lost contact during weight transfer')
            s, ds = smooth(elapsed/self.transfer_duration)
            self.roll = (1.-s)*self.roll_start + s*self.roll_target
            roll_rate = ds/self.transfer_duration*(self.roll_target-self.roll_start)
            off = (1.-s)*self.start_com_offset + s*self.support_com_offset
            plan['com_position'] = self._support_foot(snapshot) + off
            plan['com_velocity'] = ds/self.transfer_duration*(self.support_com_offset-self.start_com_offset)
            corr, cr = self._tracking_offset(snapshot, dt, elapsed >= .7*self.transfer_duration)
            plan['com_position'] += corr; plan['com_velocity'] += cr
            if elapsed >= self.transfer_duration:
                if st == 'transfer1':
                    self._set_stage('lift1', now)
                    self._event('lift1_start', now, peak_z_m=self.peak_z)
                else:
                    self._set_stage('lift2', now)
                    self._event('lift2_start', now, peak_z_m=self.peak_z)

        elif st in ('lift1','lift2'):
            swing = self.first if st=='lift1' else self.second
            self._require_contact(self._contact(snapshot, self.support), now,
                                  'Support foot lost contact during lift')
            plan['mode'][:] = 1
            plan['phase'][:] = (1 if self.support=='right' else 2)
            plan['com_position'] = self._support_foot(snapshot) + self.support_com_offset
            corr, cr = self._tracking_offset(snapshot, dt, True)
            plan['com_position'] += corr; plan['com_velocity'] += cr
            u = float(np.clip(elapsed/LIFT_S, 0., 1.)); s, ds = smooth(u)
            # z is relative to the CURRENT support ankle.
            # 1st step: support on ground -> swing must rise to platform+clearance.
            # 2nd step: support already on platform -> swing rises to just
            #           clearance above the SAME level platform top.
            rel_z_peak = self.peak_z if st=='lift1' else self.lift_clearance
            sup = self._support_foot(snapshot, True)
            target = sup.copy()
            target[0] = sup[0] + self.advance*s*float(self.forward[0])
            target[1] = self.first_y if swing==self.first else self.second_y   # own lateral line
            target[2] = sup[2] + rel_z_peak*s
            plan[swing+'_foot_position'] = target
            plan[swing+'_foot_velocity'] = np.array([
                self.advance*ds/LIFT_S*self.forward[0],
                self.advance*ds/LIFT_S*self.forward[1],
                rel_z_peak*ds/LIFT_S])
            if elapsed >= LIFT_S:
                self._set_stage('land1' if st=='lift1' else 'land2', now)

        elif st in ('land1','land2'):
            swing = self.first if st=='land1' else self.second
            self._require_contact(self._contact(snapshot, self.support), now,
                                  'Support foot lost contact during landing')
            plan['mode'][:] = 1
            plan['phase'][:] = (1 if self.support=='right' else 2)
            plan['com_position'] = self._support_foot(snapshot) + self.support_com_offset
            corr, cr = self._tracking_offset(snapshot, dt, True)
            plan['com_position'] += corr; plan['com_velocity'] += cr
            u = float(np.clip(elapsed/LAND_S, 0., 1.)); s, ds = smooth(u)
            rel_z_peak = self.peak_z if st=='land1' else self.lift_clearance
            # land height relative to current support ankle:
            # 1st step support on ground -> platform is +platform_h up
            # 2nd step support on platform -> landing at same level (~0)
            rel_z_land = self.platform_h if st=='land1' else 0.0
            sup = self._support_foot(snapshot, True)
            target = sup.copy()
            target[0] = sup[0] + self.advance*float(self.forward[0])
            target[1] = self.first_y if swing==self.first else self.second_y
            target[2] = sup[2] + rel_z_peak*(1.-s) + rel_z_land*s
            plan[swing+'_foot_position'] = target
            plan[swing+'_foot_velocity'] = np.array([0.,0.,
                -(rel_z_peak-rel_z_land)*ds/LAND_S])
            tag = 'foot1_landed' if st=='land1' else 'foot2_landed'
            if self._contact(snapshot, swing) and not any(e['stage']==tag for e in self.events):
                self._event(tag, now)
            if elapsed >= LAND_S:
                if st=='land1':
                    # CRITICAL: switch support to the foot now on the platform
                    # and transfer CoM onto it quickly, then lift the other.
                    self._set_support(self.first)
                    self._transfer(snapshot, now, TRANSFER2_S, 'transfer2')
                else:
                    self._set_stage('settle', now)

        elif st=='settle':
            # both feet on platform, level double support - the stable end state
            plan['mode'][:] = 1; plan['phase'][:] = 0
            goal = .5*(np.asarray(snapshot['right_foot'])+np.asarray(snapshot['left_foot']))
            goal = goal.copy(); goal[2] += COM_HEIGHT_M
            plan['com_position'] = goal
            plan['com_velocity'] = np.zeros(3)
            self.roll = (1.-min(1.,elapsed/SETTLE_S))*self.roll
            if elapsed >= SETTLE_S:
                self.done = True; self._set_stage('done', now)
                self._event('double_step_up_complete', now)

        elif st=='recenter':
            s, ds = smooth(elapsed/0.8)
            self.roll = (1.-s)*self.center_start_roll
            roll_rate = -ds/0.8*self.center_start_roll
            plan['com_position'] = center(snapshot)+(1.-s)*self.center_start_offset
            plan['com_velocity'] = -ds/0.8*self.center_start_offset
            if elapsed >= 0.8:
                self.done = True; self._set_stage('done', now)

        elif st=='done':
            self.roll = 0.
            plan['mode'][:] = 1; plan['phase'][:] = 0
            goal = .5*(np.asarray(snapshot['right_foot'])+np.asarray(snapshot['left_foot']))
            goal = goal.copy(); goal[2] += COM_HEIGHT_M
            plan['com_position'] = goal
            for side in ('right','left'):
                plan[side+'_foot_position'] = np.asarray(snapshot[side+'_ankle']).copy()
                plan[side+'_foot_velocity'] = np.zeros(3)
        else:
            raise RuntimeError('Unknown stage '+str(st))

        if not all(np.isfinite(v).all() for v in plan.values()):
            raise RuntimeError('Nonfinite reference')
        for side in ('right','left'):
            plan[side+'_foot_rot_matrix'] = self.foot_rotations[side].copy()
        c, s = np.cos(self.roll), np.sin(self.roll)
        plan['body_rot_matrix'] = self.rotation @ np.array([[1.,0.,0.],[0.,c,-s],[0.,s,c]])
        plan['body_ang_rate'] = np.array([roll_rate,0.,0.])
        self.last_com_reference = plan['com_position'].copy()
        return plan
