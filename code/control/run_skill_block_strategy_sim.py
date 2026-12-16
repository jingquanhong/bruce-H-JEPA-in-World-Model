"""Exploratory physics-only strategy selection with imperfect latent forecasts.

The failed precision gate remains failed. This worker is for testing how
forecast errors affect option choice, under a separately frozen protocol.
It provides no deployment or precise-trajectory qualification.
"""

from tools.project_paths import relocate as relocate_recorded_paths
import hashlib
import json
import sys
import time
from collections import deque
from pathlib import Path
import numpy as np
import torch
import run_typed_strategy_sim as worker
from shared_transfer_strategy import SharedTransferTasks
from run_landing_mpc_sim import HeightSelector
from hjepa_online_clearance import OnlineClearanceSupervisor
from hjepa_predictive_feedback import lift_selection_due
from hjepa_geometry_cost import foot_bounds
from landing_forecast_risk import risk
from observed_convex_body_geometry import ObservedConvexBodyGeometry
from physical_skill_forecast import states
from skill_block_predictor import imagine,load_blocks
from skill_macro_actions import encode


class BlockStrategySupervisor:
    observe=OnlineClearanceSupervisor.observe

    def __init__(self,checkpoint,experiment,out,obstacle,estimate,config):
        import bruce_hjepa as b
        torch.set_num_threads(2)
        self.b=b;self.out=Path(out);self.config=config;self.estimate=estimate
        self.model,self.cfg,self.artifact,self.device,_=b.load_checkpoint(Path(checkpoint))
        name='hierarchy' if self.model.num_levels==3 else 'flat'
        block_path=Path(config.skill_block_root)/name/'block_predictors.pt'
        self.blocks=load_blocks(block_path,self.device)
        self.sha=b.digest(checkpoint);self.block_sha=b.digest(block_path)
        if self.blocks['checkpoint_sha256']!=self.sha:raise ValueError('Block/encoder mismatch')
        self.pixels=deque(maxlen=9);self.proprio=deque(maxlen=9);self.actions=deque(maxlen=8)
        self.previous_time=None;self.geometry_map=None;self.decided=False
        self.body=ObservedConvexBodyGeometry()

    def choose(self,tasks,est,state,clock):
        if self.decided or tasks.plan is None or len(self.pixels)<9:return
        if not lift_selection_due(tasks.plan_clock,tasks.plan.ends[0],.08,tasks.config.feedback_prediction_ms):return
        if self.geometry_map is None:raise ValueError('Observed depth map required')
        begin=time.perf_counter();names=[];clones=[];rejected=[]
        for name in ('cross','bypass'):
            try:clone=tasks.strategy_candidate(name)
            except ValueError as error:rejected.append(dict(strategy=name,reason=str(error)));continue
            names.append(name);clones.append(clone)
        config=vars(tasks.config)
        obs=dict(pixels=np.asarray(self.pixels),proprio=np.asarray(self.proprio))
        past=encode(config,'cross',clock+np.arange(-8,0)*.02,clock)
        candidates=np.stack([encode(vars(clone.config),name,clock+np.arange(100)*.02,clock) for name,clone in zip(names,clones)])
        prediction=imagine(self.b,self.model,self.cfg,self.artifact,self.device,obs,past,candidates,self.blocks)
        observed,times=states(prediction,self.artifact)
        geometry=dict(height=tasks.config.height,near=tasks.config.near,depth=tasks.config.depth)
        details=[];scores=[]
        for p in observed:
            try:
                score,detail=risk(p,times,self.estimate,clock,self.geometry_map,geometry)
                whole=self.body.risk(p,self.geometry_map)
                overlap=whole['conservative_overlap'].any(1)
                body_cost=3*float(overlap.any())+10*float(np.diff(np.r_[0.,times])@overlap/times[-1])
                bound=foot_bounds(p)
                # Progress must include BOTH soles, rather than only the
                # farther foot. This cost is not a success label.
                progress=(max(0.,geometry['near']+geometry['depth']+.005-float(bound[-1,:,0,0].min()))/.1)**2
                score+=body_cost+progress-detail['terms']['progress']
                detail.update(whole_body_cost=body_cost,both_sole_progress_cost=progress,
                    conservative_body_risk_links=[name for i,name in enumerate(whole['links']) if whole['conservative_overlap'][:,i].any()])
            except (ValueError,RuntimeError) as error:
                score=1e6;detail=dict(rejected=str(error))
            scores.append(float(score));details.append(detail)
        selected=int(np.argmin(scores)) if min(scores)<1e6 else None
        # Save causal forecasts before committing any physical action.
        np.savez_compressed(self.out/'skill_block_imagination.npz',**obs,past_macro=past,candidates=candidates,
            observed_states=observed,times=times,**{f'level{k}':v for k,v in prediction.items()})
        if selected is not None:
            strategy=names[selected];tasks.commit_strategy(clones[selected],strategy,clock)
        else:strategy=tasks.default_strategy
        event=dict(selected=strategy,selected_by_model=selected is not None,clock=clock,strategies=names,
            scores=scores,risk=details,rejected=rejected,existing_reference_retained=selected is None,
            reference_retained_strategy=strategy if selected is None else None,
            method='exploratory_direct_latent_skill_selection',checkpoint_sha256=self.sha,block_sha256=self.block_sha,
            forecast_horizon_s=float(times[-1]),high_level_decisions=1,low_level_feedback_active=True,
            precision_gate_passed=False,precision_gate_waived_for_this_simulation_diagnostic=True,
            supervised_outcome_readout=False,future_physics_used=False,recorded_future_actions_used=False,
            future_observations_used=False,actual_guards_changed=False,hardware_qualification=False,
            wall_s=time.perf_counter()-begin)
        (self.out/'typed_strategy_decision.json').write_text(json.dumps(event,indent=2)+'\n')
        print('SKILL_BLOCK_SELECTION',json.dumps(event),flush=True);self.decided=True

    def adjust(self,command,tasks):return command


if __name__=='__main__':
    import hjepa_typed_strategy
    hjepa_typed_strategy.TypedStrategySupervisor=BlockStrategySupervisor
    worker.TypedStrategyTasks=SharedTransferTasks;worker.RuleSelector=HeightSelector
    out=Path(sys.argv[sys.argv.index('--out')+1])
    paths=[Path(__file__),Path(__file__).with_name('skill_block_predictor.py'),Path(__file__).with_name('observed_convex_body_geometry.py'),Path(__file__).with_name('observed_body_geometry.py')]
    sources={p:p.read_bytes() for p in paths}
    try:worker.main()
    finally:
        result=out/'result.json'
        if result.exists():
            value=relocate_recorded_paths(json.loads(result.read_text()));value['strategy']['decision_profile']='exploratory_skill_blocks_failed_precision_gate_retained'
            value['research_role']='Physics-only error-to-decision diagnostic; not model qualification'
            for path,data in sources.items():
                value['source_sha256'][str(path)]=hashlib.sha256(data).hexdigest();(out/'source_snapshot'/path.name).write_bytes(data)
            result.write_text(json.dumps(value,indent=2)+'\n')
