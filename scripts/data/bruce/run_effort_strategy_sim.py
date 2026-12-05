"""Matched analytic-effort ablation; no world-model weights or outcome head."""
import hashlib,json,sys
from pathlib import Path
import run_typed_strategy_sim as typed


class EffortSelector(typed.RuleSelector):
    def choose(self,tasks,est,state,clock):
        if self.done or tasks.plan is None or tasks.plan_clock>.02:return
        candidates=[]
        for strategy in ('cross','bypass'):
            try:clone=tasks.strategy_candidate(strategy)
            except ValueError:continue
            candidates.append((.05*(clone.plan.height/.06)**2,strategy))
        self.config.typed_force_strategy=min(candidates)[1]
        super().choose(tasks,est,state,clock)
        path=self.out/'typed_strategy_decision.json';record=json.loads(path.read_text())
        record.update(method='analytic_nominal_lift_only',candidate_costs=candidates,
            world_model_loaded=False,outcome_readout_loaded=False)
        path.write_text(json.dumps(record,indent=2)+'\n')


if __name__=='__main__':
    source=Path(__file__).read_bytes();typed.RuleSelector=EffortSelector
    args=sys.argv;out=Path(args[args.index('--out')+1])
    try:typed.main()
    finally:
        if (out/'result.json').exists():
            path=out/'result.json';result=json.loads(path.read_text());result['strategy']['selector']='analytic_nominal_lift_only'
            result['source_sha256'][str(Path(__file__))]=hashlib.sha256(source).hexdigest()
            (out/'source_snapshot'/Path(__file__).name).write_bytes(source)
            path.write_text(json.dumps(result,indent=2)+'\n')
