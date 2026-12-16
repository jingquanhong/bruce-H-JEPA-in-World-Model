"""Matched forecasts for the physically qualified common-start skill executor.

Route selection remains a shared observed-height rule. JEPA selects bounded
step/capture options repeatedly from current observations; it is not credited
with choosing the route. Physics and the measured preparation are unchanged.
"""

from tools.project_paths import relocate as relocate_recorded_paths
import hashlib
import json
import sys
from pathlib import Path
import bruce_lateral_capture_bypass_v2_sim as executor

FAMILY = 'common_start_captured_skills_v1'
SCHEMA = 'common_start_capture_feedback24_v12'
posture = executor.posture
known = posture.known


def run_matched():
    method = sys.argv[sys.argv.index('--method') + 1] if '--method' in sys.argv else 'rule'
    if method in ('hierarchy', 'flat'):
        folder = Path(sys.argv[sys.argv.index('--models') + 1])
        protocol = relocate_recorded_paths(json.loads((folder / 'protocol.json').read_text()))
        if protocol.get('candidate_family') != FAMILY or protocol.get('schema') != SCHEMA:
            raise ValueError('Common-start forecasts require matching executor training')
    known.compact.CompactCrossTasks = posture.PostureTransitionTasks
    known.FAMILY = FAMILY; known.SCHEMA = SCHEMA
    known.a.skill_action = posture.action_vector
    return known.main()


def main():
    posture.main = run_matched
    out = Path(sys.argv[sys.argv.index('--out') + 1])
    try:
        executor.main()
    finally:
        path = out / 'result.json'
        if path.exists():
            result = relocate_recorded_paths(json.loads(path.read_text()))
            result['strategy'].update(matched_common_capture_forecasts=True,
                learned_route_selection=False,
                route_policy='Shared observed-height rule;JEPA selects capture and lateral step options',
                matched_learned_model_available=result['strategy'].get('step_method') in ('hierarchy', 'flat'))
            source = Path(__file__)
            result['source_sha256'][str(source)] = hashlib.sha256(source.read_bytes()).hexdigest()
            (out / 'source_snapshot' / source.name).write_bytes(source.read_bytes())
            path.write_text(json.dumps(result, indent=2) + '\n')


if __name__ == '__main__': main()
