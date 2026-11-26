"""Bounded stationary PICO timing capture; no motor or shared-memory writes.

Only run when the robot is supported and the PICO port is not in use. PICO
is set to nominal streaming then returned to idle. Receive timestamps are host
timestamps; buffered frames may be merged and are not sensor-side timestamps.
"""
import json
import math
from pathlib import Path
import subprocess
import time

from Library.BRUCE_SENSE.Manager import SenseManager
from Settings.BRUCE_macros import PICO_port, PICO_baudrate


def percentile(values, fraction):
    if not values:
        return None
    items = sorted(values)
    return items[round((len(items) - 1) * fraction)]


def main():
    if subprocess.run(['fuser', PICO_port], capture_output=True).returncode == 0:
        raise RuntimeError('PICO port already owned; refusing to start')
    records = []
    sense = SenseManager(port=PICO_port, baudrate=PICO_baudrate)
    try:
        sense.send_data(pico_mode='nominal')
        start = time.monotonic()
        while time.monotonic() - start < 8:
            if sense.read_data():
                values = sense.accel.tolist() + sense.omega.tolist()
                if not all(math.isfinite(x) for x in values):
                    raise RuntimeError('non-finite IMU data')
                records.append({'t': time.monotonic(), 'accel': sense.accel.tolist(),
                                'gyro': sense.omega.tolist(),
                                'contact': sense.foot_contact.astype(int).tolist()})
            time.sleep(.001)
    finally:
        sense.send_data(pico_mode='idle')
        sense.close_port()
    dt = [b['t'] - a['t'] for a, b in zip(records, records[1:])]
    report = {'status': 'PASSIVE_SUPPORTED_RECORDING_ONLY', 'frames': len(records),
              'capture_seconds': 8, 'receive_median_s': percentile(dt, .5),
              'receive_p95_s': percentile(dt, .95), 'receive_max_s': max(dt) if dt else None,
              'contacts_seen': sorted({''.join(map(str, r['contact'])) for r in records}),
              'records': records, 'hardware_jump_attempted': False,
              'limitations': ['Host receive times, not sensor timestamps; buffered frames can merge.',
                              'Robot static and supported; no flight or landing validation.']}
    output = Path('/home/khadas/BRUCE/jump-research-20261116/sense-timing-passive-20261117.json')
    output.write_text(json.dumps(report))
    print(json.dumps({k: v for k, v in report.items() if k != 'records'}, indent=2))


if __name__ == '__main__':
    main()
