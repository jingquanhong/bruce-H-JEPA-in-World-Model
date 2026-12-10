"""Rate-limited stance hip yaw from a common world foot heading.

This uses the same kinematics as swing-leg IK. A constant -pi/2 hip angle
only means a straight foot when the torso is level; it is not a foot yaw
constraint when the torso rolls or pitches. No hardware access occurs here.
"""
import numpy as np


class ParallelFootReference:
    def __init__(self, joint_positions, heading_rotation, rate_limit=.05236):
        q = np.asarray(joint_positions, dtype=float)
        r = np.asarray(heading_rotation, dtype=float)
        if q.shape != (10,) or r.shape != (3, 3) or not np.isfinite(q).all() or not np.isfinite(r).all():
            raise ValueError('Invalid parallel-foot initial state')
        forward = np.array([r[0, 0], r[1, 0], 0.])
        if np.linalg.norm(forward) < .5:
            raise ValueError('Invalid parallel-foot heading')
        self.forward = forward / np.linalg.norm(forward)
        self.reference = q[[0, 5]].copy()
        self.rate_limit = float(rate_limit)
        if not np.isfinite(self.rate_limit) or not 0 < self.rate_limit <= .1:
            raise ValueError('Invalid parallel-foot slew rate')

    def apply(self, positions, velocities, phase, rotation, body_position,
              right_ankle, left_ankle, dt, inverse_kinematics):
        if phase not in (0, 1, 2) or not 0 < dt <= .02:
            raise ValueError('Invalid phase or control interval')
        r = np.asarray(rotation, dtype=float)
        body = np.asarray(body_position, dtype=float)
        if r.shape != (3, 3) or body.shape != (3,) or not np.isfinite(r).all() or not np.isfinite(body).all():
            raise ValueError('Invalid parallel-foot body pose')
        if phase == 0:
            # Standing must not integrate IMU yaw bias into planted-foot yaw.
            # Reset the common direction to the current torso heading while
            # idle; single-support walking keeps the last standing direction.
            forward = np.array([r[0, 0], r[1, 0], 0.])
            if np.linalg.norm(forward) < .5:
                raise ValueError('Invalid standing heading')
            self.forward = forward / np.linalg.norm(forward)
        direction = r.T @ self.forward
        for side, index, ankle, leg in ((0, 0, right_ankle, 1.), (1, 5, left_ankle, -1.)):
            stance = phase == 0 or (phase == 1 and side == 0) or (phase == 2 and side == 1)
            if not stance:
                # Swing already follows the planner's common-heading IK.
                self.reference[side] = positions[index]
                continue
            point = r.T @ (np.asarray(ankle, dtype=float) - body)
            target = float(inverse_kinematics(point, direction, leg)[0])
            if not np.isfinite(target) or not -np.pi <= target <= 0.:
                raise ValueError('Invalid parallel-foot hip IK')
            previous = self.reference[side]
            self.reference[side] += np.clip(target-previous, -self.rate_limit*dt, self.rate_limit*dt)
            positions[index] = self.reference[side]
            velocities[index] = (self.reference[side]-previous)/dt


def idle_body_orientation(desired, measured, phase):
    """Preserve roll/pitch; do not steer planted feet from idle yaw bias."""
    desired=np.asarray(desired,dtype=float)
    measured=np.asarray(measured,dtype=float)
    if desired.shape!=(3,3) or measured.shape!=(3,3) or not np.isfinite(desired).all() or not np.isfinite(measured).all():
        raise ValueError('Invalid orientation')
    if phase != 0:
        return desired.copy()
    delta=np.arctan2(measured[1,0],measured[0,0])-np.arctan2(desired[1,0],desired[0,0])
    c,s=np.cos(delta),np.sin(delta)
    return np.array([[c,-s,0.],[s,c,0.],[0.,0.,1.]])@desired
