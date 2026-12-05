"""Opt-in supervised late success readout over causal JEPA task forecasts.

Offline simulation only. This worker does not change the default validated v4
entry, physical limits, contact gates, or underlying WBC. Selection is once
before lift; physical state feedback remains active throughout execution.
"""
import hashlib,json,sys,time
from pathlib import Path
import numpy as np
import torch

import run_typed_strategy_sim as worker
from run_late_strategy_sim import LateSupervisor,LateForcedSelector,SharedTransferTasks
from hjepa_online_clearance import OnlineClearanceSupervisor
from hjepa_predictive_feedback import lift_selection_due
from hjepa_typed_strategy import imagine_strategies
from late_outcome_features import features,probability


def geometry(tasks):
    c=tasks.config
    return dict(height=c.height,depth=c.depth,near=c.near,width=c.obstacle_width,y_min=c.obstacle_y_min,y_max=c.obstacle_y_max)


class LearnedLateSelector(LateSupervisor):
    def __init__(self,checkpoint,experiment,out,obstacle,estimate,config):
        super().__init__(checkpoint,experiment,out,obstacle,estimate,config)
        payload=torch.load(config.late_outcome_readout,map_location='cpu',weights_only=False)
        self.method='hierarchy' if self.model.num_levels>1 else 'flat'
        if payload[f'short_{self.method}_checkpoint_sha256']!=self.checkpoint_sha:raise ValueError('Late readout model mismatch')
        self.readout=payload['heads'][self.method]
        self.readout_sha=self.b.digest(config.late_outcome_readout)

    def choose(self,tasks,est,state,clock):
        if self.decided or tasks.plan is None or len(self.pixels)<9 or not self.decision_due(tasks):return
        from bruce_geometry_decoder import decode_latent_geometry
        started=time.perf_counter();obs=dict(pixels=np.asarray(self.pixels),proprio=np.asarray(self.proprio));past=np.asarray(self.actions)
        actions,predictions,clones,names,rejected=imagine_strategies(self.b,self.model,self.cfg,self.artifact,self.device,
            obs,past,tasks,self.estimate,clock)
        scores=[];selected=None
        if names:
            decoded=decode_latent_geometry(predictions[1],self.cfg,self.artifact)
            x=np.stack([features(obs['proprio'][-1],geometry(tasks),name,pred) for name,pred in zip(names,decoded)])
            scores=probability(self.readout,x).tolist();index=int(np.argmax(scores));selected=names[index]
            tasks.commit_strategy(clones[index],selected,clock)
            np.savez_compressed(self.out/'late_outcome_imagination.npz',**obs,past_actions=past,candidates=actions,
                features=x,**{f'level{k}':v for k,v in predictions.items()})
        event=dict(selected=selected,strategies=names,scores=scores,rejected=rejected,clock=clock,plan_clock=tasks.plan_clock,
            method='supervised_late_'+self.method,readout_sha256=self.readout_sha,checkpoint_sha256=self.checkpoint_sha,
            world_model_used=True,supervised_outcome_readout=True,probabilities_calibrated=False,
            future_physics_used=False,recorded_future_actions_used=False,outcome_labels_used=False,horizon_s=.24,
            hierarchy_top_down_score_used=False,wall_s=time.perf_counter()-started)
        if selected is None:event.update(existing_reference_retained=True,reference_retained_strategy=tasks.default_strategy)
        (self.out/'typed_strategy_decision.json').write_text(json.dumps(event,indent=2)+'\n');self.decided=True
        print('LATE_OUTCOME_SELECTION',json.dumps(event),flush=True)


class CausalLateSelector(LateForcedSelector):
    observe=OnlineClearanceSupervisor.observe

    def __init__(self,checkpoint,experiment,out,obstacle,estimate,config):
        from collections import deque
        super().__init__(checkpoint,experiment,out,obstacle,estimate,config)
        self.pixels=deque(maxlen=9);self.proprio=deque(maxlen=9);self.actions=deque(maxlen=8);self.previous_time=None
        self.readout=torch.load(config.late_outcome_readout,map_location='cpu',weights_only=False)['heads']['causal_only']
        self.readout_sha=hashlib.sha256(Path(config.late_outcome_readout).read_bytes()).hexdigest()

    def choose(self,tasks,est,state,clock):
        if self.done or tasks.plan is None or len(self.proprio)<9:return
        if not lift_selection_due(tasks.plan_clock,tasks.plan.ends[0],.08,tasks.config.feedback_prediction_ms):return
        names=[];clones=[];rejected=[]
        for name in ('cross','bypass'):
            try:clone=tasks.strategy_candidate(name)
            except ValueError as error:rejected.append(dict(strategy=name,reason=str(error)));continue
            names.append(name);clones.append(clone)
        x=np.stack([features(self.proprio[-1],geometry(tasks),name) for name in names]);scores=probability(self.readout,x)
        index=int(np.argmax(scores));tasks.commit_strategy(clones[index],names[index],clock);self.done=True
        event=dict(selected=names[index],strategies=names,scores=scores.tolist(),rejected=rejected,clock=clock,
            method='supervised_late_causal_only',world_model_used=False,supervised_outcome_readout=True,probabilities_calibrated=False,
            readout_sha256=self.readout_sha,future_physics_used=False,recorded_future_actions_used=False,outcome_labels_used=False)
        (self.out/'typed_strategy_decision.json').write_text(json.dumps(event,indent=2)+'\n')
        print('LATE_CAUSAL_SELECTION',json.dumps(event),flush=True)


if __name__=='__main__':
    import hjepa_typed_strategy
    hjepa_typed_strategy.TypedStrategySupervisor=LearnedLateSelector
    worker.TypedStrategyTasks=SharedTransferTasks;worker.RuleSelector=CausalLateSelector
    out=Path(sys.argv[sys.argv.index('--out')+1]);paths=[Path(__file__),Path(__file__).with_name('late_outcome_features.py')]
    snapshots={path:path.read_bytes() for path in paths}
    try:worker.main()
    finally:
        if (out/'result.json').exists():
            result=json.loads((out/'result.json').read_text());result['strategy']['decision_profile']='opt_in_supervised_late_readout'
            for path,data in snapshots.items():
                result['source_sha256'][str(path)]=hashlib.sha256(data).hexdigest();(out/'source_snapshot'/path.name).write_bytes(data)
            (out/'result.json').write_text(json.dumps(result,indent=2)+'\n')
