"""Offline projection of a nominal modeled pose onto one horizontal plane.

The projected pose is not a measured robot state and must not be sent to
motors. Frame XYZ heights and joint limits are checked numerically.
"""
import numpy as np
import pinocchio as pin
from scipy.optimize import least_squares


NAMES = ('right_toe', 'right_heel', 'left_toe', 'left_heel')


def project(model, desc, q):
    q = np.array(q, dtype=float, copy=True)
    ids = [model.getFrameId(n) for n in NAMES]
    data = model.createData()
    pin.framesForwardKinematics(model, data, q)
    before = np.array([data.oMf[i].translation.copy() for i in ids])
    target = before.copy()
    target[:, 2] = before[:, 2].mean()
    original = q[7:].copy()
    lower = np.asarray(desc['joint_lower']) + .01
    upper = np.asarray(desc['joint_upper']) - .01
    if np.any(original < lower) or np.any(original > upper):
        raise ValueError('original model pose outside research joint margin')

    def residual(joints):
        trial = q.copy()
        trial[7:] = joints
        data = model.createData()
        pin.framesForwardKinematics(model, data, trial)
        feet = np.array([data.oMf[i].translation.copy() for i in ids])
        xyz = feet - target
        # Prioritise a shared floor, with soft XY and joint-change penalties.
        return np.r_[xyz[:, 2] * 10., xyz[:, :2].ravel(), (joints - original) * .001]

    solution = least_squares(residual, original, bounds=(lower, upper),
                             max_nfev=1000, ftol=1e-12, xtol=1e-12, gtol=1e-12)
    if not solution.success:
        raise RuntimeError('level ground projection did not converge')
    q[7:] = solution.x
    data = model.createData()
    pin.framesForwardKinematics(model, data, q)
    after = np.array([data.oMf[i].translation.copy() for i in ids])
    spread = float(np.ptp(after[:, 2]))
    change = float(np.max(np.abs(solution.x - original)))
    if spread > .0001 or change > .2:
        raise ValueError('projection exceeds research floor or joint-change bound')
    return q, {'foot_heights_before_m': before[:, 2].tolist(),
               'foot_heights_after_m': after[:, 2].tolist(), 'spread_after_m': spread,
               'maximum_joint_change_rad': change,
               'maximum_xy_change_m': float(np.max(np.linalg.norm(after[:, :2] - before[:, :2], axis=1))),
               'physical_pose_validated': False}
