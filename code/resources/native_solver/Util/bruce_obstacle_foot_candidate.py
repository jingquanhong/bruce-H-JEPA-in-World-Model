"""Offline-only sensor-gated foot clearance candidate; no actuator access.
front is ankle-to-near-edge distance; depth is obstacle depth.
The foot clears the far edge and lands back on the original floor.
Not a validated whole-body controller and not a dynamics simulation.
"""
import numpy as np
from Util.quasistatic_crossstep import validate, yaw_rotation, base_plan, center, smooth

TRANSFER_S = 1.5
TRANSFER_TIMEOUT_S = 4.
LIFT_S = 1.0
ADVANCE_S = 1.2
LAND_S = 1.
SHIFT_S = .8
CENTER_S = .8
CONTACT_DWELL_S = .08
READY_DWELL_S = .2


class BruceObstacleFoot:
    def __init__(self, snapshot, leg, now, platform_h=.08, front=.10,
                 advance=.25, lift_clearance=.025, support_lean_deg=0.,
                 tracking_integral_gain=1.2, obstacle_depth=.08, crouch_m=0.):
        validate(snapshot)
        values = [now, platform_h, front, advance, lift_clearance,
                  support_lean_deg, tracking_integral_gain, obstacle_depth, crouch_m]
        if not np.isfinite(values).all():
            raise ValueError('Step-up parameters must be finite')
        if not .01 <= obstacle_depth <= .15:
            raise ValueError('Obstacle depth must be 1..15 cm')
        if not 0. <= crouch_m <= .06:
            raise ValueError('Crouch must be 0..6 cm')
        self.obstacle_depth = float(obstacle_depth)
        if leg not in ('left', 'right'):
            raise ValueError('Invalid swing leg')
        if not .01 <= platform_h <= .10 or not .06 <= front <= .30:
            raise ValueError('Candidate height must be 1..10 cm; front 6..30 cm')
        if not .04 <= advance <= .30 or not .005 <= lift_clearance <= .05:
            raise ValueError('Invalid forward displacement or clearance')
        if support_lean_deg != 0. or not 0 <= tracking_integral_gain <= 2.:
            raise ValueError('Upright torso and bounded integral gain required')
        self.rotation = yaw_rotation(snapshot['rotation'])
        self.forward, self.left_axis = self.rotation[:, 0], self.rotation[:, 1]
        width = float(self.left_axis @ (np.asarray(snapshot['left_ankle'])-snapshot['right_ankle']))
        if not .10 <= width <= .21:
            raise ValueError('Initial ankle separation outside 10..21 cm')
        if not np.all(np.asarray(snapshot['contacts']) > .5):
            raise ValueError('All four contacts required before step-up')
        tilt = np.degrees(np.arccos(np.clip(snapshot['rotation'][2, 2], -1., 1.)))
        if tilt > 3. or np.linalg.norm(snapshot['velocity'][:2]) > .025:
            raise ValueError('Step-up requires a settled upright starting stance')
        self.leg = leg
        self.support = 'left' if leg == 'right' else 'right'
        self.platform_h, self.front, self.advance = float(platform_h), float(front), float(advance)
        self.clearance, self.peak_z = float(lift_clearance), platform_h+lift_clearance
        self.support_start = np.array(snapshot[self.support+'_ankle'], copy=True)
        self.swing_start = np.array(snapshot[leg+'_ankle'], copy=True)
        self.swing_offset = self.swing_start-self.support_start
        # Require toe/heel geometry for hardware snapshots; conservative defaults
        # permit synthetic offline fixtures, not a claim of measured geometry.
        self.toe_extent = float(self.forward @ (np.asarray(snapshot.get(leg+'_toe', self.swing_start+self.forward*.07))-self.swing_start))
        self.heel_extent = float(self.forward @ (self.swing_start-np.asarray(snapshot.get(leg+'_heel', self.swing_start-self.forward*.05))))
        if not 0 <= self.toe_extent <= .12 or not 0 <= self.heel_extent <= .12:
            raise ValueError('Invalid toe/heel geometry')
        if advance < front+self.obstacle_depth+self.heel_extent+.01:
            raise ValueError('Ankle target leaves heel at the near edge; increase advance or reposition')
        for key in (leg+'_toe', leg+'_heel'):
            if key not in snapshot:
                raise ValueError('Explicit foot geometry required for obstacle clearance')
        self.floor_z = min(float(snapshot[leg+'_toe'][2]), float(snapshot[leg+'_heel'][2]))
        self.foot_rotations = {s: yaw_rotation(snapshot.get(s+'_rotation', self.rotation)) for s in ('right', 'left')}
        self.com_height = float(snapshot['com'][2]-snapshot[self.support+'_foot'][2])-crouch_m
        if not .22 <= self.com_height <= .42:
            raise ValueError('Initial CoM height outside candidate envelope')
        self.start_com_offset = np.asarray(snapshot['com'])-snapshot[self.support+'_foot']
        self.support_com_offset = np.zeros(3)
        self.support_com_offset[2] = self.com_height
        self.integral_gain = float(tracking_integral_gain)
        self.integral_offset = 0.
        self.events = []; self.stage = 'transfer'; self.t0 = float(now)
        self.last_sample_time = float(now)
        self.last_com_reference = np.array(snapshot['com'], copy=True)
        self.last_swing_offset = self.swing_offset.copy()
        self.landed_offset = None
        self.contact_lost_since = None; self.ready_since = None
        self.landing_contact_since = None; self.air_seen = False
        self.done = False; self.aborted = None
        self._event('transfer', now, leg=leg)

    def _event(self, name, now, **details):
        self.events.append(dict(stage=name, time=float(now), **details))

    def _set_stage(self, name, now):
        self.stage = name; self.t0 = float(now); self.contact_lost_since = None
        self._event(name, now, leg=self.leg)

    def _support(self, snapshot, ankle=False):
        return np.asarray(snapshot[self.support+('_ankle' if ankle else '_foot')])

    def _contact(self, snapshot, side):
        v = snapshot['contacts'][:2] if side == 'right' else snapshot['contacts'][2:]
        return bool(np.any(np.asarray(v) > .5))

    def _require_contact(self, present, now, message):
        if present:
            self.contact_lost_since = None
        elif self.contact_lost_since is None:
            self.contact_lost_since = now
        elif now-self.contact_lost_since > .1:
            raise RuntimeError(message)

    def _abort(self, reason, now):
        self.aborted = reason
        self._set_stage('fault_hold', now)
        self._event('obstacle_crossing_not_completed', now, reason=reason)

    def sample(self, snapshot, now, continue_step=True):
        validate(snapshot)
        if not np.isfinite(now) or now < self.last_sample_time:
            raise ValueError('Invalid step-up clock')
        dt = min(now-self.last_sample_time, .02); self.last_sample_time = now
        elapsed = now-self.t0
        plan = base_plan(snapshot, self.rotation)
        sup = self._support(snapshot)
        ankle = self._support(snapshot, True)
        swing_velocity = np.zeros(3)
        off = self.last_swing_offset.copy()
        active = self.stage not in ('transfer', 'cancelled')
        if self.stage == 'transfer':
            self._require_contact(self._contact(snapshot, 'left') and self._contact(snapshot, 'right'), now,
                                  'Foot contact lost during weight transfer')
            if not continue_step:
                self.aborted = 'cancelled_before_liftoff'; self.done = True
                self._set_stage('cancelled', now)
            else:
                s, ds = smooth(elapsed/TRANSFER_S)
                plan['com_position'] = sup+(1-s)*self.start_com_offset+s*self.support_com_offset
                plan['com_velocity'] = ds/TRANSFER_S*(self.support_com_offset-self.start_com_offset)
                error = np.asarray(snapshot['com'])-(sup+self.support_com_offset)
                ready = (np.linalg.norm(error[:2]) < .012 and abs(error[2]) < .01 and
                         np.linalg.norm(snapshot['velocity'][:2]) < .025 and
                         self._contact(snapshot, self.support))
                if ready and elapsed >= TRANSFER_S:
                    if self.ready_since is None: self.ready_since = now
                    if now-self.ready_since >= READY_DWELL_S:
                        self._set_stage('lift', now)
                else:
                    self.ready_since = None
                if elapsed > TRANSFER_TIMEOUT_S and self.stage == 'transfer':
                    # Both feet remain down; retain the last reference, report
                    # failure and do not lift just because a timer expired.
                    self.aborted = 'weight_transfer_unconfirmed'; self.done = True
                    self._set_stage('cancelled', now)
        elif self.stage in ('lift', 'advance', 'land'):
            self._require_contact(self._contact(snapshot, self.support), now,
                                  'Support foot lost contact during step-up')
            plan['mode'][:] = 1.; plan['phase'][:] = 1. if self.support == 'right' else 2.
            plan['com_position'] = sup+self.support_com_offset
            if not continue_step:
                self._abort('operator_cancelled_in_air', now)
            elif self.stage == 'lift':
                s, ds = smooth(elapsed/LIFT_S)
                off = self.swing_offset+np.array([0., 0., self.peak_z*s])
                swing_velocity[2] = self.peak_z*ds/LIFT_S
                self.air_seen |= not self._contact(snapshot, self.leg)
                if elapsed >= LIFT_S:
                    actual_height = float(snapshot[self.leg+'_ankle'][2]-ankle[2]-self.swing_offset[2])
                    if self.air_seen and actual_height >= self.platform_h+.5*self.clearance:
                        self._set_stage('advance', now)
                    else:
                        self.last_swing_offset = off.copy()
                        self._abort('foot_height_or_liftoff_unconfirmed', now)
            elif self.stage == 'advance':
                s, ds = smooth(elapsed/ADVANCE_S)
                off = self.swing_offset+self.forward*self.advance*s+np.array([0., 0., self.peak_z])
                swing_velocity = self.forward*self.advance*ds/ADVANCE_S
                actual_height = float(snapshot[self.leg+'_ankle'][2]-ankle[2]-self.swing_offset[2])
                if actual_height < self.platform_h+.25*self.clearance:
                    self._abort('insufficient_measured_edge_clearance', now)
                elif min(float(snapshot[self.leg+'_toe'][2]), float(snapshot[self.leg+'_heel'][2])) < self.floor_z+self.platform_h+.005:
                    self._abort('toe_or_heel_clearance_unconfirmed', now)
                elif self.air_seen and self._contact(snapshot, self.leg):
                    self._abort('unexpected_contact_above_floor', now)
                elif elapsed >= ADVANCE_S:
                    actual_forward = float(self.forward @ (np.asarray(snapshot[self.leg+'_ankle'])-ankle-self.swing_offset))
                    if actual_forward < self.front+self.obstacle_depth+self.heel_extent+.005:
                        self._abort('foot_has_not_cleared_near_edge', now)
                    else:
                        self._set_stage('land', now)
            elif self.stage == 'land':
                s, ds = smooth(elapsed/LAND_S)
                off = self.swing_offset+self.forward*self.advance
                off[2] += self.peak_z*(1-s)
                swing_velocity[2] = -self.peak_z*ds/LAND_S
                height = float(snapshot[self.leg+'_ankle'][2]-ankle[2]-self.swing_offset[2])
                touched = (self.air_seen and self._contact(snapshot, self.leg)
                           and abs(height) <= .012)
                if self.air_seen and self._contact(snapshot, self.leg) and height > .012:
                    self.last_swing_offset = off.copy()
                    self._abort('unexpected_raised_landing', now)
                if touched and self.stage == 'land':
                    if self.landing_contact_since is None:
                        self.landing_contact_since = now
                        self.landed_offset = np.asarray(snapshot[self.leg+'_ankle'])-ankle
                    # Stop pushing down at the first plausible contact.
                    off = self.landed_offset.copy(); swing_velocity[:] = 0.
                    if now-self.landing_contact_since >= CONTACT_DWELL_S:
                        self._set_stage('settle', now)
                else:
                    self.landing_contact_since = None
                if elapsed >= LAND_S+.3 and self.stage == 'land' and self.landing_contact_since is None:
                    self.last_swing_offset = off.copy()
                    self._abort('landing_contact_unconfirmed', now)
        elif self.stage in ('settle', 'done'):
            self._require_contact(self._contact(snapshot, 'right') and self._contact(snapshot, 'left'), now,
                                  'Contact lost after step-up landing')
            plan['mode'][:] = 1.; plan['phase'][:] = 0.
            plan['com_position'] = sup+self.support_com_offset
            off = self.landed_offset.copy()
            if elapsed >= SHIFT_S and self.stage == 'settle':
                self.done = True; self._set_stage('done', now)
                self._event('single_foot_cleared_obstacle_and_landed_on_floor', now)
        elif self.stage == 'fault_hold':
            if elapsed > 1.:
                raise RuntimeError('Step-up fault hold expired: '+str(self.aborted))
            # No unsupported double-stance declaration and no fictitious success.
            # This requires the physical support; the supervisor exposes fault
            # status and the operator can stop it using the existing controls.
            plan['mode'][:] = 1.; plan['phase'][:] = 1. if self.support == 'right' else 2.
            plan['com_position'] = sup+self.support_com_offset
        elif self.stage == 'cancelled':
            plan['com_position'] = self.last_com_reference.copy()
        else:
            raise RuntimeError('Unknown step-up stage')
        if active and self.stage != 'cancelled':
            if self.stage == 'fault_hold':
                off = self.last_swing_offset.copy(); swing_velocity[:] = 0.
            plan[self.leg+'_foot_position'] = ankle+off
            plan[self.leg+'_foot_velocity'] = swing_velocity
        self.last_swing_offset = off.copy()
        for side in ('left', 'right'):
            plan[side+'_foot_rot_matrix'] = self.foot_rotations[side].copy()
        if not all(np.isfinite(v).all() for v in plan.values()):
            raise RuntimeError('Nonfinite step-up reference')
        self.last_com_reference = plan['com_position'].copy()
        return plan
