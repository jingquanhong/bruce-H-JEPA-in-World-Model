"""Benchmark candidate jump QP on synthetic input; never connects to robot.

This is not a realtime test or a complete control loop; OS scheduling,
kinematics, sensor reads and actuator I/O are deliberately not measured.
"""
import os
for key in ('OPENBLAS_NUM_THREADS', 'OMP_NUM_THREADS', 'MKL_NUM_THREADS'):
    os.environ[key] = '1'
import json
from pathlib import Path
import time
import numpy as np
from jump_core import AccelerationTask, JumpQP
from test_jump_core import fixture


def pct(values, fraction):
    values = sorted(values)
    return values[round((len(values) - 1) * fraction)]


def main():
    qp = JumpQP()
    data = fixture()
    jacobian = np.zeros((10, 16))
    jacobian[:, 6:] = np.eye(10)
    times = []
    failures = []
    for i in range(620):
        # Exercise updates of both contact state and numerical task weights.
        data['active'][:] = 1 if (i // 20) % 2 == 0 else 0
        data['tasks'] = [AccelerationTask(jacobian, np.zeros(10),
                         np.full(10, .1 * np.sin(i * .03)), np.full(10, .5))]
        t0 = time.perf_counter()
        try:
            result = qp.solve(**data)
            if result['status'] != 'solved':
                failures.append({'iteration': i, 'status': result['status']})
        except Exception as error:
            failures.append({'iteration': i, 'error': repr(error)})
        elapsed = time.perf_counter() - t0
        if i >= 20:
            times.append(elapsed)
    report = {'status': 'SYNTHETIC_QP_TIMING_ONLY', 'samples': len(times),
              'warmup_iterations': 20, 'median_ms': pct(times, .5) * 1000,
              'p95_ms': pct(times, .95) * 1000, 'p99_ms': pct(times, .99) * 1000,
              'maximum_ms': max(times) * 1000,
              'over_2ms': sum(t > .002 for t in times), 'failures': failures,
              'hardware_io': False, 'physical_jump_validated': False,
              'limitations': ['Synthetic matrices, no full robot model or real sensor input.',
                              'Timing excludes dynamics, estimation, serial I/O and real-time scheduling.',
                              'No torque-speed, temperature or landing-impact validation.']}
    path = Path(__file__).with_name('benchmark-jump-qp-offline-20261117.json')
    path.write_text(json.dumps(report, indent=2))
    print(json.dumps(report, indent=2))


if __name__ == '__main__':
    main()
