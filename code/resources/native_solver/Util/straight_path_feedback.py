"""Step-pair lateral odometry feedback; no hardware or shared-memory access."""
import math
import numpy as np


class StraightPathFeedback:
    def __init__(self):
        self.anchor = None
        self.sides = {}
        self.correction = 0.
        self.max_velocity = .015
        self.max_acceleration = .03

    def reset(self, position, heading):
        position = np.asarray(position, dtype=float)
        if position.shape != (3,) or not np.isfinite(position).all() or not math.isfinite(heading):
            raise ValueError('Invalid straight-path anchor')
        self.anchor = position.copy()
        self.left = np.array([-math.sin(heading), math.cos(heading), 0.])
        self.sides.clear()
        self.correction = 0.

    def sample(self, position, velocity, stance, dt):
        if self.anchor is None:
            raise ValueError('Straight-path anchor is not initialized')
        position = np.asarray(position, dtype=float)
        velocity = np.asarray(velocity, dtype=float)
        if (position.shape != (3,) or velocity.shape != (3,) or
                not np.isfinite(position).all() or not np.isfinite(velocity).all() or
                stance not in (-1, 1) or not math.isfinite(dt) or not 0 < dt <= .3):
            raise ValueError('Invalid lateral odometry sample')
        error = float(self.left @ (position - self.anchor))
        speed = float(self.left @ velocity)
        # Average opposing support phases so ordinary left/right sway is not
        # mistaken for persistent translation. Each side is replaced every step.
        self.sides[stance] = (error, speed)
        paired = len(self.sides) == 2
        center_error = sum(v[0] for v in self.sides.values()) / len(self.sides)
        center_speed = sum(v[1] for v in self.sides.values()) / len(self.sides)
        demand = 0.
        if paired:
            e = math.copysign(max(abs(center_error) - .005, 0.), center_error)
            v = math.copysign(max(abs(center_speed) - .005, 0.), center_speed)
            demand = float(np.clip(-.4 * e - .3 * v, -self.max_velocity, self.max_velocity))
        change = float(np.clip(demand - self.correction,
                               -self.max_acceleration * dt, self.max_acceleration * dt))
        self.correction += change
        return self.correction, dict(paired=paired, lateral_error_m=center_error,
                                     lateral_velocity_m_s=center_speed,
                                     correction_m_s=self.correction)
