"""Bounded process cleanup while maintaining the existing watchdog heartbeat.

No hardware IO. The watchdog remains active: heartbeat stops if the parent
dies or blocks outside these bounded waits. Process termination and a failed
exit are reported, not treated as a normal cleanup.
"""
import subprocess
import time


def wait_with_heartbeat(process, heartbeat, timeout, *, interval=0.1):
    if timeout <= 0 or interval <= 0:
        raise ValueError('timeouts must be positive')
    deadline = time.monotonic() + timeout
    while True:
        heartbeat.touch()
        remaining = deadline - time.monotonic()
        if remaining <= 0:
            raise subprocess.TimeoutExpired(process.args, timeout)
        try:
            return process.wait(timeout=min(interval, remaining))
        except subprocess.TimeoutExpired:
            pass


def stop_children(children, heartbeat):
    """Wait for already-signalled children, then bound terminate escalation."""
    forced = []
    for name, process in children.items():
        try:
            wait_with_heartbeat(process, heartbeat, 4.0)
        except subprocess.TimeoutExpired:
            forced.append(name)
            process.terminate()
            wait_with_heartbeat(process, heartbeat, 2.0)
    return forced
