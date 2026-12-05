"""Post-hoc action-invariance ablation; low-level controller stays unchanged."""
import hashlib
import json
import sys
from pathlib import Path
import run_skill_block_strategy_sim as base
from canonical_controller_macro import imagine


if __name__=='__main__':
    import hjepa_typed_strategy
    base.imagine=imagine
    hjepa_typed_strategy.TypedStrategySupervisor=base.BlockStrategySupervisor
    base.worker.TypedStrategyTasks=base.SharedTransferTasks
    base.worker.RuleSelector=base.HeightSelector
    out=Path(sys.argv[sys.argv.index('--out')+1])
    paths=[Path(__file__),Path(__file__).with_name('canonical_controller_macro.py'),Path(__file__).with_name('run_skill_block_strategy_sim.py')]
    sources={p:p.read_bytes() for p in paths}
    try:base.worker.main()
    finally:
        path=out/'result.json'
        if path.exists():
            r=json.loads(path.read_text());r['strategy']['decision_profile']='posthoc_canonical_controller_action_ablation'
            for source,data in sources.items():
                r['source_sha256'][str(source)]=hashlib.sha256(data).hexdigest();(out/'source_snapshot'/source.name).write_bytes(data)
            path.write_text(json.dumps(r,indent=2)+'\n')
