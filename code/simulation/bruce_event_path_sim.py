"""Opt-in path event cost; original terminal-only implementation stays saved."""

from tools.project_paths import relocate as relocate_recorded_paths
import argparse
import hashlib
import json
from pathlib import Path
import sys
import bruce_event_repair_sim as simulation
from bruce_event_path_cost import path_capture_cost


def main():
    p=argparse.ArgumentParser(add_help=False)
    p.add_argument('--event-cost',choices=['path','terminal'],default='path')
    options,remaining=p.parse_known_args();sys.argv=[sys.argv[0],*remaining]
    out=Path(remaining[remaining.index('--out')+1])
    if options.event_cost=='path':simulation.capture_cost=path_capture_cost
    try:simulation.main()
    finally:
        path=out/'result.json'
        if path.exists():
            row=relocate_recorded_paths(json.loads(path.read_text()));row['strategy']['event_cost_scope']=options.event_cost
            if options.event_cost=='path':
                row['strategy']['event_objective']='Intermediate double-support capture and all-event tilt,plus terminal tracking and original fixed objective'
            for source in [Path(__file__),Path(__file__).with_name('bruce_event_path_cost.py')]:
                row['source_sha256'][str(source)]=hashlib.sha256(source.read_bytes()).hexdigest()
                (out/'source_snapshot'/source.name).write_bytes(source.read_bytes())
            path.write_text(json.dumps(row,indent=2)+'\n')


if __name__=='__main__':main()
