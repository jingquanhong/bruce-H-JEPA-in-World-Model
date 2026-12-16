"""Audited evaluation labels without modifying frozen physical run artifacts.

Only a real observed coordinate guard with saved sensor evidence can be
reclassified. Import/package errors and hypothetical forecast errors remain
software failures. No control, model, guard threshold or success is changed.
"""

from tools.project_paths import relocate as relocate_recorded_paths
import hashlib,json
from pathlib import Path
import numpy as np


def digest(path):
    result=hashlib.sha256()
    with Path(path).open('rb') as f:
        for block in iter(lambda:f.read(1024*1024),b''):result.update(block)
    return result.hexdigest()


def load_run_result(run):
    run=Path(run);raw=relocate_recorded_paths(json.loads((run/'result.json').read_text()));path=run/'evaluation_label.json'
    if not path.exists():return raw
    audit=relocate_recorded_paths(json.loads(path.read_text()))
    for file,expected in audit['evidence_sha256'].items():
        if digest(Path(file))!=expected:raise ValueError('Evaluation guard evidence changed: '+file)
    if raw['success'] or audit['success'] or audit['outcome']!='observed_coordinate_guard':
        raise ValueError('Evaluation label cannot create a success')
    return dict(raw,outcome=audit['outcome'],evaluation_label_audit=audit,raw_outcome=raw['outcome'])


def classify_observed_guard(run,log):
    run=Path(run);log=Path(log)
    if (run/'evaluation_label.json').exists():load_run_result(run);return True
    file=run/'result.json'
    if not file.exists() or not log.exists():return False
    result=relocate_recorded_paths(json.loads(file.read_text()));text=log.read_text()
    if result['outcome']!='software_error' or result['success']:return False
    required=('native_sensor_estimator.py','native_to_urdf_state(q,dq)','ValueError: Hip Euler singularity margin')
    if not all(s in text for s in required):return False
    with np.load(run/'trace.npz') as trace:
        packets=trace['sensor_packets'];n=len(trace['physics'])
        if not len(packets) or not n:return False
        last=packets[-1];q=last[1:11]
        denominator=[float(1-(np.cos(q[o+1]-np.pi/2)*np.sin(q[o+2]))**2) for o in (0,5)]
        if not np.isfinite(denominator).all() or min(denominator)>=.04:return False
        if not 0<=len(trace['state'])-10*n<10:return False
        discarded=dict(state_rows=len(trace['state'])-10*n,truth_rows=len(trace['truth_robot_state'])-10*n,
            sensor_rows=len(packets)-10*n,video_frames_max=1)
    audit=dict(outcome='observed_coordinate_guard',success=False,
        reason='Actual sensor coordinate conversion reached its existing admissibility margin; a controller operating failure, not an import or imagined-state exception',
        guard_threshold=.04,last_observed_denominators=denominator,last_sensor_time_s=float(last[0]),
        complete_20ms_blocks=n,partial_tail_excluded_only_from_aligned_dataset=discarded,
        raw_artifacts_unchanged=True,control_and_model_unchanged=True,not_reexecuted=True,
        evidence_sha256={str(p.resolve()):digest(p) for p in [file,run/'trace.npz',log]})
    (run/'evaluation_label.json').write_text(json.dumps(audit,indent=2)+'\n');return True
