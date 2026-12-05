"""Experimental terminal COM task using only observed active toe/heel points.

The support set matches the native WBC's point-force representation. No mesh
bounds, simulator contacts, root wrench, or robot I/O are used here. This is an
opt-in simulation experiment, not a change to the existing default controller.
"""
import numpy as np


def support_hull(points):
    points = sorted(set(map(tuple, np.asarray(points, dtype=float).reshape(-1, 2))))
    if len(points) < 3:
        return np.asarray(points, dtype=float).reshape(-1, 2)

    def cross(a, b, c):
        return np.cross(np.asarray(b)-a, np.asarray(c)-a).item()

    lower, upper = [], []
    for chain, sequence in ((lower, points), (upper, reversed(points))):
        for point in sequence:
            while len(chain) > 1 and cross(chain[-2], chain[-1], point) <= 0:
                chain.pop()
            chain.append(point)
    return np.asarray(lower[:-1] + upper[:-1])


def project_support(point, hull):
    point = np.asarray(point, dtype=float)
    if len(hull) == 0:
        raise ValueError('Cannot request ground CoP without observed contact')
    if len(hull) == 1:
        return hull[0].copy()
    edges = list(zip(hull, np.roll(hull, -1, axis=0)))
    if len(hull) > 2 and all(np.cross(b-a, point-a) >= -1e-12 for a, b in edges):
        return point.copy()
    candidates = []
    for a, b in edges:
        edge = b-a
        candidates.append(a + np.clip((point-a)@edge/(edge@edge), 0., 1.)*edge)
    return min(candidates, key=lambda p: float(np.sum((p-point)**2))).copy()


class ObservedContactTerminal:
    def __init__(self, omega, height_target, forward_bias=.02):
        if not np.isfinite([omega, height_target, forward_bias]).all() or omega <= 0:
            raise ValueError('Invalid terminal reference parameters')
        self.omega = float(omega)
        self.height_target = float(height_target)
        self.forward_bias = float(forward_bias)
        self.diagnostics = []

    def sample(self, clock, est, origin):
        origin = np.asarray(origin, dtype=float)
        position = np.asarray(est['com_position'], dtype=float)-origin
        velocity = np.asarray(est['com_velocity'], dtype=float)
        bits = np.asarray(est['foot_contacts'], dtype=float)
        if bits.shape != (4,) or not np.isin(bits, [0., 1.]).all():
            raise ValueError('Expected four observed toe/heel contact bits')
        points = np.asarray([est[f'{side}_{part}_position'] for side in ('right', 'left')
                             for part in ('toe', 'heel')], dtype=float)-origin
        ankles = np.asarray([est[f'{side}_ankle_position'] for side in ('right', 'left')])-origin
        if points.shape != (4, 3) or not np.isfinite(np.r_[position, velocity, points.ravel(), ankles.ravel()]).all():
            raise ValueError('Invalid observed terminal kinematics')
        active = points[bits.astype(bool), :2]
        hull = support_hull(active)
        center = ankles[:, :2].mean(axis=0)+[self.forward_bias, 0.]
        dcm = position[:2]+velocity[:2]/self.omega
        desired_cop = 2*dcm-center
        if len(hull):
            cop = project_support(desired_cop, hull)
            acceleration = np.clip(self.omega**2*(position[:2]-cop), -3., 3.)
            distance = float(np.linalg.norm(dcm-project_support(dcm, hull)))
        else:
            # No invented contact: the WBC still has zero bounds on all point
            # forces. Damping references cannot support the floating base.
            cop = np.full(2, np.nan)
            acceleration = np.clip(-2*self.omega*velocity[:2], -3., 3.)
            distance = np.nan
        c = position.copy(); c[2] = self.height_target
        v = velocity.copy(); v[2] = 0.
        a = np.r_[acceleration, 0.]
        self.diagnostics.append(np.r_[clock, bits, position, velocity, dcm, desired_cop,
                                       cop, distance, len(hull), acceleration])
        return c, v, a
