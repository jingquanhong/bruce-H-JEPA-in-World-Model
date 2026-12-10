"""Development-only shared-transfer late selector; no complete-option head.

No new training or frozen-test label fitting. The early head is invalid at a
late decision time, so it is explicitly not loaded in this development worker.
"""

from tools.project_paths import relocate as relocate_recorded_paths
import hashlib,json,sys
from pathlib import Path
import run_typed_strategy_sim as worker
from shared_transfer_strategy import SharedTransferTasks
from hjepa_typed_strategy import TypedStrategySupervisor
from hjepa_predictive_feedback import lift_selection_due


class LateSupervisor(TypedStrategySupervisor):
    def __init__(self,checkpoint,experiment,out,obstacle,estimate,config):
        config.typed_outcome_probe=None
        super().__init__(checkpoint,experiment,out,obstacle,estimate,config)
    def decision_due(self,tasks):
        return lift_selection_due(tasks.plan_clock,tasks.plan.ends[0],.08,tasks.config.feedback_prediction_ms)


class LateForcedSelector(worker.RuleSelector):
    def choose(self,tasks,est,state,clock):
        if self.done or tasks.plan is None:return
        if not lift_selection_due(tasks.plan_clock,tasks.plan.ends[0],.08,tasks.config.feedback_prediction_ms):return
        selected=getattr(self.config,'typed_force_strategy',None) or tasks.default_strategy
        tasks.commit_strategy(tasks.strategy_candidate(selected),selected,clock);self.done=True
        (self.out/'typed_strategy_decision.json').write_text(json.dumps(dict(selected=selected,clock=clock,
            method='forced_late_shared_transfer',decision_before_swing=True),indent=2)+'\n')


if __name__=='__main__':
    import hjepa_typed_strategy
    hjepa_typed_strategy.TypedStrategySupervisor=LateSupervisor
    worker.TypedStrategyTasks=SharedTransferTasks;worker.RuleSelector=LateForcedSelector
    paths=[Path(__file__),Path(__file__).with_name('shared_transfer_strategy.py'),Path(__file__).with_name('terminal_contact_recovery.py'),Path(__file__).with_name('exponential_capture_reference.py')];sources={p:p.read_bytes() for p in paths}
    args=sys.argv;out=Path(args[args.index('--out')+1])
    try:worker.main()
    finally:
        if (out/'result.json').exists():
            path=out/'result.json';result=relocate_recorded_paths(json.loads(path.read_text()));result['strategy']['decision_profile']='late_shared_transfer_development'
            decision=relocate_recorded_paths(json.loads((out/'typed_strategy_decision.json').read_text())) if (out/'typed_strategy_decision.json').exists() else {}
            default=next((e['strategy'] for e in result['strategy']['events'] if e.get('kind')=='shared_transfer_default'),'bypass')
            strategy=decision.get('selected') or default
            result['strategy']['type']=strategy
            if strategy=='bypass':
                qualified=bool(result['success'] and result.get('detour_route_audit',{}).get('horizontal_detour_verified',False))
                result['strategy']['qualified_bypass']=qualified
                if result['success'] and not qualified:result.update(success=False,outcome='detour_route_not_satisfied',trial_complete=False)
            for source,data in sources.items():
                result['source_sha256'][str(source)]=hashlib.sha256(data).hexdigest()
                (out/'source_snapshot'/source.name).write_bytes(data)
            path.write_text(json.dumps(result,indent=2)+'\n')
