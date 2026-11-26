"""Summarise actual logged timing/contact coverage without any robot I/O.

A slow observation log can detect long gaps but cannot establish the timing
or reliability of short real liftoff and landing events.
"""
import argparse
import collections
import json
import math
from pathlib import Path


def percentile(values, p):
    if not values:
        return None
    a = sorted(values)
    index = (len(a) - 1) * p
    lower = int(index)
    upper = min(lower + 1, len(a) - 1)
    return a[lower] + (a[upper] - a[lower]) * (index - lower)


def summarize(records, debounce_s=0.015):
    times = [float(r['observed_monotonic']) for r in records]
    if len(times) < 2 or not all(math.isfinite(t) for t in times):
        raise ValueError('at least two finite timestamps required')
    periods = [b - a for a, b in zip(times, times[1:])]
    if any(dt <= 0 for dt in periods):
        raise ValueError('timestamps must increase')
    states = collections.Counter()
    for r in records:
        contacts = r['live_contacts']
        if len(contacts) != 4 or any(c not in (0, 1) for c in contacts):
            raise ValueError('invalid contact data')
        states[''.join(str(int(c)) for c in contacts)] += 1
    return {
        'status': 'OFFLINE_OBSERVATION_COVERAGE_ONLY',
        'records': len(times),
        'duration_s': times[-1] - times[0],
        'period_median_s': percentile(periods, 0.5),
        'period_p95_s': percentile(periods, 0.95),
        'period_max_s': max(periods),
        'periods_exceeding_debounce': sum(dt > debounce_s for dt in periods),
        'interval_count': len(periods),
        'hypothetical_flight_debounce_s': debounce_s,
        'contact_state_counts': dict(sorted(states.items())),
        'physical_liftoff_validated': False,
        'limitations': [
            'Observation timing is not source sensor update timing.',
            'No contact waveform calibration, flight or touchdown evidence.',
            'A sample interval exceeding debounce cannot validate that debounce.',
        ],
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('input', type=Path)
    parser.add_argument('--out', required=True, type=Path)
    args = parser.parse_args()
    report = summarize(json.loads(args.input.read_text())['records'])
    args.out.write_text(json.dumps(report, indent=2))
    print(json.dumps(report, indent=2))


if __name__ == '__main__':
    main()
