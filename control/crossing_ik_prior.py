"""Optional geometric joint-target prior, not a physical success certificate.

No simulator pose writes or root forces are used. PPO still controls residual
joint targets, and all trials undergo the same unassisted physical screening.
"""
import numpy as np
import pinocchio as pin
from scipy.optimize import least_squares
import bruce_expert as bx


def solve_joint_reference(row, feet, base, lower, upper):
    initial = row.copy()
    initial[:3] = base
    q = bx.row_to_pin(initial)
    model = bx._PIN['model']
    data = model.createData()
    frames = [model.getFrameId('ankle_pitch_link_' + s) for s in ('r', 'l')]
    mapping = [(model.joints[i].idx_q, bx._ROW_SLOT[model.names[i]])
               for i in range(2, model.njoints) if model.names[i] in bx._ROW_SLOT]
    def forward(x):
        for iq, slot in mapping:
            q[iq] = x[slot]
        pin.forwardKinematics(model, data, q)
        pin.updateFramePlacements(model, data)
        return np.array([data.oMf[f].translation for f in frames]), \
               np.array([data.oMf[f].rotation[:, 1] for f in frames])
    def residual(x):
        pos, forward_axis = forward(x)
        # Position, foot pitch/yaw, and a very weak posture preference. Foot
        # roll is deliberately free: BRUCE has no ankle-roll actuator.
        return np.r_[25 * (pos - feet).ravel(),
                     forward_axis[:, [1, 2]].ravel(), .01 * (x - row[6:16])]
    result = least_squares(residual, row[6:16], bounds=(lower + .011, upper - .011),
                           max_nfev=150, ftol=1e-8, xtol=1e-8, gtol=1e-8)
    actual, _ = forward(result.x)
    return result.x.astype(np.float32), float(np.max(np.linalg.norm(actual - feet, axis=1)))
