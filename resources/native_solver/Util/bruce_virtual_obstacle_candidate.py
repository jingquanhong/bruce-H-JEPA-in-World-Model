"""Offline-only two-foot reference coordinator; no motor or shared-memory IO.

Geometry convention: width across the robot, depth along travel, height up.
An assumed empty-floor obstacle is NOT an observed obstacle.
"""
import numpy as np
from Util.bruce_obstacle_foot_candidate import BruceObstacleFoot
from Util.quasistatic_crossstep import validate, yaw_rotation, base_plan, smooth


class VirtualObstacleCross:
    def __init__(self, snapshot, now, width=.50, depth=.08, height=.08,
                 toe_gap=.02, clearance=.025, landing_margin=.015,
                 crouch_m=.04, leading='right'):
        validate(snapshot)
        params = [now, width, depth, height, toe_gap, clearance, landing_margin, crouch_m]
        if not np.isfinite(params).all():
            raise ValueError('Nonfinite obstacle parameters')
        if not .2 <= width <= .8 or not .01 <= depth <= .15 or not .01 <= height <= .10:
            raise ValueError('Obstacle dimensions outside candidate envelope')
        if not .015 <= toe_gap <= .08 or not .005 <= landing_margin <= .04:
            raise ValueError('Invalid virtual obstacle placement or landing margin')
        if leading not in ('right', 'left'):
            raise ValueError('Invalid leading leg')
        self.rotation = yaw_rotation(snapshot['rotation'])
        self.forward = self.rotation[:, 0]
        self.lateral = self.rotation[:, 1]
        for side in ('right', 'left'):
            for point in ('toe', 'heel'):
                if side+'_'+point not in snapshot:
                    raise ValueError('Explicit foot geometry required')
        lateral_center = .5*float(self.lateral @ (snapshot['right_ankle']+snapshot['left_ankle']))
        if any(abs(float(self.lateral @ snapshot[s+'_ankle'])-lateral_center) > width/2-.025
               for s in ('right', 'left')):
            raise ValueError('Feet are outside the virtual obstacle width')
        self.near = max(float(self.forward @ snapshot[s+'_toe']) for s in ('right', 'left')) + toe_gap
        self.far = self.near + depth
        self.goals = {}
        for side in ('right', 'left'):
            heel_extent = float(self.forward @ (snapshot[side+'_ankle']-snapshot[side+'_heel']))
            self.goals[side] = self.far + heel_extent + landing_margin
        self.order = [leading, 'left' if leading == 'right' else 'right']
        self.height, self.depth, self.width = height, depth, width
        self.clearance, self.crouch_m = clearance, crouch_m
        self.index = 0
        self.done = False
        self.aborted = None
        self.stage = 'leading_foot'
        self.events = []
        self.sequence = self._sequence(snapshot, now)
        self.last_sample_time = float(now)

    def _sequence(self, snapshot, now):
        leg = self.order[self.index]
        x = float(self.forward @ snapshot[leg+'_ankle'])
        return BruceObstacleFoot(snapshot, leg, now, platform_h=self.height,
                                 front=self.near-x, advance=self.goals[leg]-x,
                                 lift_clearance=self.clearance,
                                 obstacle_depth=self.depth,
                                 crouch_m=self.crouch_m if self.index == 0 else 0.)

    def sample(self, snapshot, now, continue_step=True):
        validate(snapshot)
        if not np.isfinite(now) or now < self.last_sample_time:
            raise ValueError('Invalid obstacle-sequence clock')
        self.last_sample_time = float(now)
        if self.stage in ('leading_foot', 'trailing_foot'):
            plan = self.sequence.sample(snapshot, now, continue_step)
            if self.sequence.done:
                if self.sequence.aborted:
                    self.aborted = self.sequence.aborted
                    self.stage = 'cancelled'
                    self.done = True
                    self.hold = plan
                elif self.index == 0:
                    self.events.append(dict(event='leading_foot_grounded_beyond_far_edge', time=now))
                    self.index = 1
                    self.sequence = self._sequence(snapshot, now)
                    self.stage = 'trailing_foot'
                else:
                    self.events.append(dict(event='trailing_foot_grounded_beyond_far_edge', time=now))
                    self.stage = 'recenter'
                    self.t0 = now
                    self.start_com = plan['com_position'].copy()
                    self.target_com = .5*(snapshot['right_foot']+snapshot['left_foot'])
                    self.target_com[2] = self.start_com[2]
            return plan
        if self.stage == 'cancelled':
            return {k: v.copy() for k, v in self.hold.items()}
        plan = base_plan(snapshot, self.rotation)
        if not np.all(np.asarray(snapshot['contacts']) > .5):
            raise RuntimeError('Contacts lost during recentering')
        s, ds = smooth((now-self.t0)/.8)
        plan['com_position'] = self.start_com+s*(self.target_com-self.start_com)
        plan['com_velocity'] = ds/.8*(self.target_com-self.start_com)
        if self.stage == 'recenter' and now-self.t0 >= .8:
            for side in ('right', 'left'):
                if self.forward @ snapshot[side+'_heel'] < self.far+.005:
                    raise RuntimeError('Heel has not cleared far edge')
            if np.linalg.norm(snapshot['com']-self.target_com) < .015:
                self.done = True
                self.stage = 'done'
                self.events.append(dict(event='both_feet_beyond_virtual_obstacle', time=now))
            elif now-self.t0 > 3.:
                raise RuntimeError('Recentering unconfirmed')
        return plan
