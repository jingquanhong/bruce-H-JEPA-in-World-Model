"""Approximate one-level-floor heel-to-toe impact transition, offline only.

This rigid impulse and post-impact screen is not a compliant contact simulator
or a hardware controller. In particular, do not use it to start a robot.
"""
import json
from pathlib import Path
import numpy as np
import osqp
import pinocchio as pin
from scipy import sparse
from current_model import build
from landing_brake_research import run as brake_four_contacts

ROOT = Path(__file__).resolve().parent


def evaluate(event, acceleration):
    heights = np.asarray(event['heights_above_heel_plane_m'])
    report = {'heel_braking_target_m_s2': acceleration,
              'event_foot_heights_above_plane_m': heights.tolist()}
    # Require the integration step to resolve all nominal contacts to 0.1 mm.
    if np.max(np.abs(heights)) > .0001:
        report['outcome'] = 'NOT_EVALUATED_CONTACT_GEOMETRY_OR_TIMESTEP'
        return report
    model, _ = build(ROOT / 'model-export-corrected.json')
    q = np.asarray(event['model_configuration'])
    v = np.asarray(event['model_velocity'])
    data = model.createData()
    H = pin.crba(model, data, q).copy()
    H = np.triu(H) + np.triu(H, 1).T
    pin.computeJointJacobians(model, data, q)
    pin.updateFramePlacements(model, data)
    names = ('right_toe', 'right_heel', 'left_toe', 'left_heel')
    J = np.vstack([pin.getFrameJacobian(model, data, model.getFrameId(n),
                                        pin.LOCAL_WORLD_ALIGNED)[:3] for n in names])
    W = J @ np.linalg.solve(H, J.T)
    before = J @ v
    friction = []
    for foot in range(4):
        block = np.zeros((5, 12)); i = foot * 3
        block[0, i + 2] = 1
        block[1:5, i:i + 3] = [[1, 1, -.5], [1, -1, -.5], [-1, 1, -.5], [-1, -1, -.5]]
        friction.append(block)
    A = np.vstack([W, *friction])
    lo = np.r_[-before, np.tile([0., -np.inf, -np.inf, -np.inf, -np.inf], 4)]
    hi = np.r_[-before, np.tile([np.inf, 0., 0., 0., 0.], 4)]
    solver = osqp.OSQP()
    solver.setup(P=sparse.csc_matrix(W + np.eye(12) * 1e-8), q=before,
                 A=sparse.csc_matrix(A), l=lo, u=hi, verbose=False,
                 eps_abs=1e-6, eps_rel=1e-6, max_iter=30000, polishing=False)
    result = solver.solve()
    report['four_point_impact_solver_status'] = result.info.status
    report['preimpact_contact_velocity_m_s'] = before.reshape(4, 3).tolist()
    if result.info.status != 'solved':
        report['outcome'] = 'FOUR_POINT_STICKING_IMPACT_INFEASIBLE_IN_MODEL'
        return report
    post = v + np.linalg.solve(H, J.T @ result.x)
    report['postimpact_contact_velocity_max_m_s'] = float(abs(J @ post).max())
    impact = {'model_configuration': q.tolist(), 'postimpact_model_velocity': post.tolist()}
    brake = brake_four_contacts(impact, acceleration, dt=.0001)
    report.update(outcome='MODEL_ONLY_FOUR_POINT_BRAKING_SCREEN',
                  postimpact_state=impact,postimpact_braking=brake)
    return report


def main():
    source = json.loads((ROOT / 'level-ground-heel-brake-dt01ms-20261117.json').read_text())
    cases = [evaluate(c['event_state'], c['target_acceleration_m_s2'])
             for c in source['cases'] if c.get('event_state')]
    report = {'status': 'RIGID_CONTACT_TRANSITION_MODEL_ONLY', 'cases': cases,
              'hardware_actuation': False, 'physical_jump_validated': False,
              'landing_controller_validated': False,
              'limitations': ['Model assumes rigid level terrain and simultaneous heel/toe clusters.',
                              'Unmeasured mass, inertia, friction and impact compliance.',
                              'No motor bandwidth, thermal load, sensor delays or torque tracking.',
                              'Stopping downward speed is not verified stable standing.']}
    (ROOT / 'heel-to-four-transition-20261117.json').write_text(json.dumps(report, indent=2))
    print(json.dumps([{k: v for k, v in c.items() if k != 'postimpact_braking'} |
                      {'brake_failure': c['postimpact_braking']['failure'],
                       'downward_speed_reduced': c['postimpact_braking']['model_downward_speed_reduced'],
                       'brake_samples': len(c['postimpact_braking']['rows'])}
                      if 'postimpact_braking' in c else c for c in cases], indent=2))


if __name__ == '__main__':
    main()
