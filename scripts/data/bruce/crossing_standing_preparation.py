"""Move COM references from native initialization to a crossing stance.

Only task references are generated. Measured stability gates the start of the
crossing; this module has no simulator state setters or hardware interfaces.
"""
import numpy as np


class StandingPreparation:
    def __init__(self, initial_com, feet, target_x, target_z, duration,
                 transition_seconds=2., timeout=3.,position_tolerance=.012):
        if not 0 < transition_seconds <= duration:
            raise ValueError('Preparation requires a positive transition within standing duration')
        self.initial = np.asarray(initial_com).copy()
        self.target = self.initial.copy()
        self.target[0] = np.mean(feet[:, 0]) + target_x
        self.target[2] = target_z
        self.feet = np.asarray(feet).copy()
        self.duration = duration
        self.transition = transition_seconds
        self.timeout = timeout
        self.position_tolerance=position_tolerance
        self.stable_since = None
        self.motion_start = None
        self.events = []

    def sample(self, clock, measured, contact, body_up):
        u = np.clip((clock - self.duration + self.transition) / self.transition, 0., 1.)
        blend = u**3 * (10. - 15.*u + 6.*u*u)
        derivative = 30.*u*u*(1.-u)**2 / self.transition
        second = 60.*u*(1.-3.*u+2.*u*u) / self.transition**2
        delta = self.target-self.initial
        if clock >= self.duration:
            ready = (measured is not None and np.all(contact) and body_up > .98
                     and np.linalg.norm(measured['com']-self.target) < self.position_tolerance
                     and np.linalg.norm(measured['velocity']) < .05)
            if ready and self.stable_since is None:
                self.stable_since = clock
            if not ready:
                self.stable_since = None
            if self.stable_since is not None and clock-self.stable_since >= .2:
                self.motion_start = clock
                self.events.append(dict(event='measured_stance_ready', time=clock,
                    measured_com=np.asarray(measured['com']).tolist(),
                    measured_velocity=np.asarray(measured['velocity']).tolist()))
            if clock > self.duration+self.timeout and self.motion_start is None:
                raise RuntimeError('Preparation did not reach measured balanced stance; crossing withheld')
        return (0, self.initial+delta*blend, delta*derivative, delta*second,
                self.feet.copy(), np.zeros((2,3)), np.zeros((2,3)), [0,1])
