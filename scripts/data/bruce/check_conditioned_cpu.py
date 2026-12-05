"""Replay recorded feedback; no robot dependencies, buses or writes."""
import os
for name in ('OPENBLAS_NUM_THREADS', 'OMP_NUM_THREADS', 'MKL_NUM_THREADS'):
    os.environ[name] = '1'
from pathlib import Path
import hashlib
import json
import time
import numpy as np


def main():
    root = Path(__file__).resolve().parent
    os.environ['BRUCE_URDF'] = str(root/'assets/urdf/bruce_no_arms.urdf')
    for rel, expected in json.loads((root/'manifest.json').read_text()).items():
        if hashlib.sha256((root/rel).read_bytes()).hexdigest() != expected:
            raise RuntimeError('Hash mismatch: '+rel)
    from conditioned_crossing_cpu import ConditionedCrossingCPU, unpack_state
    inputs = np.load(root/'recorded_feedback.npz')
    controller = ConditionedCrossingCPU(inputs['initial_row'],
        json.loads((root/'profile.json').read_text()))
    commands = []; durations = []; clock = 0.
    for row, contact in zip(inputs['state'], inputs['contacts']):
        state = unpack_state(row, contact)
        start = time.perf_counter()
        commands.append(controller.command(state, clock))
        durations.append(1000*(time.perf_counter()-start))
        clock += .005
    errors = []
    for accepted, expected in zip(inputs['accepted_sequence'], inputs['requested']):
        actual = commands[int(accepted)] if accepted >= 0 else np.zeros(10)
        errors.append(float(np.max(np.abs(actual-expected))))
    result = dict(passed=max(errors)<.02, updates=len(commands),
        maximum_replay_error_Nm=max(errors),
        feedback_storage='float32; bounded numeric comparison with frozen simulator request',
        cpu_ms=dict(zip(('median','p95','p99','max'),
            map(float, np.percentile(durations, [50,95,99,100])))),
        cycles_over_5ms=int(np.sum(np.array(durations)>5)),
        cycles_over_10ms=int(np.sum(np.array(durations)>10)),
        hardware_io=False, hardware_qualified=False)
    (root/'conditioned_cpu_check.json').write_text(json.dumps(result, indent=2)+'\n')
    print(json.dumps(result), flush=True)
    if not result['passed']: raise RuntimeError('Replay mismatch')


if __name__ == '__main__': main()
