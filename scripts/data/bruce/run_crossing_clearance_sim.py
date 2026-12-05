"""Forced development crossing only; no world-model gate promotion or test claim."""
import hashlib
import json
import sys
from pathlib import Path
import run_typed_strategy_sim as worker
from run_late_strategy_sim import LateForcedSelector
from crossing_clearance_option import CrossingClearanceTasks


if __name__ == '__main__':
    worker.TypedStrategyTasks = CrossingClearanceTasks
    worker.RuleSelector = LateForcedSelector
    paths = [Path(__file__), Path(__file__).with_name('crossing_clearance_option.py'),
             Path(__file__).with_name('run_late_strategy_sim.py')]
    sources = {p: p.read_bytes() for p in paths}
    out = Path(sys.argv[sys.argv.index('--out') + 1])
    try:
        worker.main()
    finally:
        path = out / 'result.json'
        if path.exists():
            result = json.loads(path.read_text())
            result['strategy']['decision_profile'] = 'development_crossing_clearance_02_only'
            result['strategy']['crossing_clearance_m'] = .02
            result['strategy']['actual_guards_changed'] = False
            result['strategy']['learned_model_used'] = False
            for source, data in sources.items():
                result['source_sha256'][str(source)] = hashlib.sha256(data).hexdigest()
                (out / 'source_snapshot' / source.name).write_bytes(data)
            path.write_text(json.dumps(result, indent=2) + '\n')
