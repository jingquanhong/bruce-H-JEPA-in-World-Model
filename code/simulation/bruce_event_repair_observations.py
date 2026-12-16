"""Retain pre-decision physical failures without fabricating event supervision."""

from tools.project_paths import relocate as relocate_recorded_paths
import json
from pathlib import Path
import numpy as np
from bruce_event_prediction_test import source_windows
from bruce_step_delivery import audit


def available_sources(cases):
    eligible=[];zero_target=[]
    for case in cases:
        run=Path(case['run']);path=run/'step_decisions.jsonl'
        if path.exists() and path.read_text().strip():eligible.append(case);continue
        result=relocate_recorded_paths(json.loads((run/'result.json').read_text()))
        if result['success']:raise ValueError('Successful run is missing decision records')
        zero_target.append(dict(run=str(run),seed=case['seed'],physical_outcome=result['outcome'],
            reason='Physical failure before first high-level decision; no event-conditioned target exists',
            raw_data_retained=True,synthetic_targets_added=False))
    return eligible,zero_target


def windows(cases):
    eligible,zero_target=available_sources(cases)
    return source_windows(eligible),zero_target


def audit_case(case):
    run=Path(case['run']);path=run/'step_decisions.jsonl'
    if path.exists() and path.read_text().strip():return audit(case)
    r=relocate_recorded_paths(json.loads((run/'result.json').read_text()))
    if r['success']:raise ValueError('Missing decisions cannot validate success')
    with np.load(run/'trace.npz') as z:
        phy=z['physics']
        no_root=bool(np.max(abs(phy[:,3]))<1e-7)
        envelope=bool(np.all(abs(z['applied_motor_torque'])<=z['motor_envelope']+1e-5))
        observed=not r['feedback']['receives_base_truth'] and not r['feedback']['receives_contact_force']
        if not(no_root and envelope and observed):raise ValueError('Invalid physical failure trace')
        energy=float(np.sum(z['applied_motor_torque']**2)*.001)
    return dict(case,success=False,outcome=r['outcome'],route='not_started',
        checks=dict(no_root_support=no_root,torque_within_envelope=envelope,observed_feedback_only=observed,
            full_soles_beyond_far_face=False,three_second_hold=False,no_collision=not r['metrics']['obstacle_contact']),
        failure_before_first_decision=True,duration_s=r['time_s'],cycles=0,replanning_decisions=0,
        learned_replanning_decisions=0,remaining_phase_decisions=0,selected_indices=[],maximum_observation_lag_s=None,
        torque_squared_time_Nm2_s=energy,max_tilt_deg=r['max_tilt_deg'],max_speed_rad_s=r['metrics']['max_motor_speed_rad_s'])
