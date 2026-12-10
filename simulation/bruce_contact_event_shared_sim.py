"""Opt-in identical event policy with per-decision shared frozen encoding."""

from tools.project_paths import relocate as relocate_recorded_paths
import json
from pathlib import Path
import sys
import hashlib
import bruce_contact_event_sim as simulation
from bruce_contact_event_encoding import shared_encoding_scope

COUNTS = dict(requests=0, executions=0, hits=0)
ORIGINAL_SELECT = simulation.select


def select(*args, **kwargs):
    with shared_encoding_scope() as count:
        result = ORIGINAL_SELECT(*args, **kwargs)
    for key in COUNTS:
        COUNTS[key] += count[key]
    return result


def main():
    simulation.select = select
    out = Path(sys.argv[sys.argv.index('--out')+1])
    try:
        simulation.main()
    finally:
        path = out/'result.json'
        if path.exists():
            row = relocate_recorded_paths(json.loads(path.read_text()))
            row['strategy'].update(shared_encoding_within_decision=True, shared_encoding_counts=COUNTS,
                cross_decision_cached_predictions=False, controller_and_event_policy_unchanged=True)
            for source in [Path(__file__), Path(__file__).with_name('bruce_contact_event_encoding.py')]:
                row['source_sha256'][str(source)] = hashlib.sha256(source.read_bytes()).hexdigest()
                (out/'source_snapshot'/source.name).write_bytes(source.read_bytes())
            path.write_text(json.dumps(row,indent=2)+'\n')


if __name__ == '__main__':
    main()
