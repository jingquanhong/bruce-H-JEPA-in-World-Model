"""Record fields already returned by the original driver, without extra reads.

Install in the motor worker before its original read/write wrapper. This hook
does not enable motors, change register lists or alter returned responses.
Buffered output can lose the last incomplete buffer on abrupt process death.
"""
import json
from pathlib import Path
import time
import fcntl
import numpy as np


DTYPE = np.dtype([
    ('read_begin_monotonic_ns', '<i8'), ('read_end_monotonic_ns', '<i8'),
    ('realtime_ns', '<i8'), ('sequence', '<i8'), ('motor_id', '<i4', (10,)),
    ('status', '<i4', (10,)), ('position_rad', '<f4', (10,)),
    ('velocity_rad_s', '<f4', (10,)), ('iq_A', '<f4', (10,)),
    ('input_voltage_V', '<f4', (10,)), ('valid', 'u1', (10,)),
])


class MotorExchangeRecorder:
    def __init__(self, directory):
        directory = Path(directory)
        self.stream = (directory/'motor-exchanges.bin').open('xb', buffering=1024*1024)
        self.sequence = 0
        self.last_flush = time.monotonic()
        self.errors = 0
        self.live_file=(directory/'motor-live.bin').open('w+b')
        self.live_file.truncate(DTYPE.itemsize)
        self.live=np.memmap(self.live_file,dtype=DTYPE,mode='r+',shape=(1,))
        self.live['sequence']=-1
        (directory/'motor-exchanges-schema.json').write_text(json.dumps(dict(
            dtype=DTYPE.descr, record_bytes=DTYPE.itemsize, byte_order='little',
            torque_conversion='motor torque Nm = .35 * iq_A; factory constant, not calibrated load-cell torque',
            scope='Only fields already returned by original read/exchange calls; no extra motor queries',
            timestamps='Host request/response interval; individual device sampling times unavailable',
            termination='Trailing incomplete record must be ignored; final buffered records may be lost after abrupt kill',
            errors_are_logged_without_interrupting_original_control=True), indent=2)+'\n')

    def record(self, begin, end, ids, fields, response):
        try:
            row = np.zeros(1, dtype=DTYPE)
            row['read_begin_monotonic_ns'] = begin
            row['read_end_monotonic_ns'] = end
            row['realtime_ns'] = time.time_ns()
            row['sequence'] = self.sequence
            row['status'] = -1
            self.sequence += 1
            mapping = dict(present_position='position_rad', present_velocity='velocity_rad_s',
                           present_iq='iq_A', input_voltage='input_voltage_V')
            for name in mapping.values(): row[name] = np.nan
            for k, motor_id in enumerate(ids[:10]):
                row['motor_id'][0,k] = motor_id
                value = response[k] if response is not None and k < len(response) else None
                if value is None: continue
                row['status'][0,k] = value[1]
                good = True
                for source, dest in mapping.items():
                    if source not in fields:
                        good = False
                        continue
                    number = value[0][fields.index(source)]
                    row[dest][0,k] = number
                    good = good and np.isfinite(number)
                row['valid'][0,k] = good
            self.stream.write(row.tobytes())
            try:
                fcntl.flock(self.live_file,fcntl.LOCK_EX|fcntl.LOCK_NB)
            except BlockingIOError:
                pass  # Never wait for a telemetry reader in the motor loop.
            else:
                try:self.live[:]=row
                finally:fcntl.flock(self.live_file,fcntl.LOCK_UN)
            if time.monotonic()-self.last_flush > .25:
                self.stream.flush()
                self.last_flush = time.monotonic()
        except Exception:
            # A logger error must not crash or change the original motor loop.
            self.errors += 1

    def close(self):
        self.stream.close()
        self.live.flush();self.live_file.close()


def install(manager_class, recorder):
    originals = {}
    for name in ('bulk_read', 'bulk_read_write'):
        original = getattr(manager_class, name)
        originals[name] = original
        def wrapper(self, *args, _original=original, **kwargs):
            begin = time.monotonic_ns()
            response = _original(self, *args, **kwargs)
            end = time.monotonic_ns()
            if len(args) >= 2:
                fields = list(args[1])
                if 'present_position' in fields and 'present_velocity' in fields:
                    recorder.record(begin, end, list(args[0]), fields, response)
            return response
        setattr(manager_class, name, wrapper)
    return originals
