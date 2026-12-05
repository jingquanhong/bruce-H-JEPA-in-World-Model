"""Post-hoc control ablation: same long model/risk, no added velocity bias.

Separates strategy selection from online task modifications. Old frozen runs
remain untouched. This is not an additional untouched test protocol.
"""
import hashlib,json,sys
from pathlib import Path
import run_landing_mpc_sim as mpc


class ChoiceOnly(mpc.LandingSupervisor):
    def choose(self,tasks,est,state,clock):
        if self.decided:return
        super().choose(tasks,est,state,clock)


if __name__=='__main__':
    import hjepa_typed_strategy
    mpc.BIAS_BANK=[[0.,0.]]
    hjepa_typed_strategy.TypedStrategySupervisor=ChoiceOnly
    mpc.worker.TypedStrategyTasks=mpc.SharedTransferTasks
    out=Path(sys.argv[sys.argv.index('--out')+1]);data=Path(__file__).read_bytes()
    try:mpc.worker.main()
    finally:
        if (out/'result.json').exists():
            path=out/'result.json';result=json.loads(path.read_text());result['strategy']['decision_profile']='long_risk_choice_only_zero_added_bias_posthoc_ablation'
            result['source_sha256'][str(Path(__file__))]=hashlib.sha256(data).hexdigest()
            (out/'source_snapshot'/Path(__file__).name).write_bytes(data);path.write_text(json.dumps(result,indent=2)+'\n')
