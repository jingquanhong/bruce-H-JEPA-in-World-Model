"""Audit whether a model's fixed contact points share one level ground plane.

Offline only, no robot IO and no changes to the user's simulation. The level
ground assumption is explicit; this is not a measurement of the real floor.
"""
import json
from pathlib import Path
import numpy as np
import pinocchio as pin
from current_model import build
from integrate_push_research import run

ROOT = Path(__file__).resolve().parent
NAMES = ('right_toe', 'right_heel', 'left_toe', 'left_heel')


def main():
    flight = json.loads((ROOT / 'foot-placement-fine-flight-best-20261117.json').read_text())
    cfg = flight['push_configuration']
    push = run(cfg['accel_m_s2'], cfg['push_s'], cfg['taper_s'], .001,
               initial_depth_m=cfg['depth_m'],
               body_damping_weight=cfg['body_damping_weight'],
               angular_momentum_weight=cfg['angular_momentum_weight'])
    q = np.asarray(push['samples'][0]['model_configuration'])
    model, _ = build(ROOT / 'model-export-corrected.json')
    data = model.createData()
    pin.framesForwardKinematics(model, data, q)
    z = np.array([data.oMf[model.getFrameId(name)].translation[2] for name in NAMES])
    end_relative = np.asarray(flight['cases'][0]['samples'][-1]['foot_heights_m'])
    initial_above_lowest = z - min(z)
    endpoint_above_lowest = initial_above_lowest + end_relative
    report = {'status': 'LEVEL_GROUND_CONTACT_MODEL_INCONSISTENT',
              'contact_names': NAMES,
              'nominal_initial_contact_z_m': z.tolist(),
              'height_spread_m': float(np.ptp(z)),
              'initial_heights_above_lowest_contact_m': initial_above_lowest.tolist(),
              'old_flight_final_heights_relative_to_each_initial_contact_m': end_relative.tolist(),
              'flight_final_heights_above_one_hypothetical_level_plane_m': endpoint_above_lowest.tolist(),
              'comparison_tolerance_m': .0001,
              'four_initial_points_match_level_ground': bool(np.ptp(z) <= .0001),
              'flight_contact_validation': False, 'hardware_io': False,
              'limitations': ['Assumes a level ground plane and rigid model geometry.',
                  'The initial pose and model are approximations, not a real foot-height measurement.',
                  'A single plane chosen through the lowest point is an illustration, not terrain calibration.',
                  'Previous per-contact ground heights must not be treated as a level-ground jump.']}
    (ROOT / 'ground-geometry-audit-20261117.json').write_text(json.dumps(report, indent=2))
    print(json.dumps(report, indent=2))


if __name__ == '__main__':
    main()
