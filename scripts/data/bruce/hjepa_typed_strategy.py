"""Typed strategy search through feedback-coupled JEPA imagination.

No future physical rollout is used by the selector. A supervised outcome head,
when supplied, is recorded separately from the self-supervised world model.
"""
from pathlib import Path
import json,time
import numpy as np
import torch
from hjepa_online_clearance import OnlineClearanceSupervisor
from hjepa_predictive_feedback import coupled_candidates,forecast_validity,predicted_motor_risk,top_down_score,lift_selection_due
from hjepa_geometry_cost import latent_proprio
from hjepa_option_outcome import features as crossing_features

STRATEGIES=('cross','bypass')
PARAMETER=dict(clearance=None,bias=[0.,0.])


def typed_features(predictions,cfg,artifact,geometry,strategies):
    parameters=[dict(clearance=.06,bias=[0.,0.]) for _ in strategies]
    common=crossing_features(predictions,cfg,artifact,geometry,parameters)
    state=latent_proprio(predictions[1],artifact)
    return np.c_[common,np.array([[s=='cross',s=='bypass'] for s in strategies],dtype=float),
        np.full(len(strategies),geometry['y_min']),np.full(len(strategies),geometry['y_max']),
        state[:,-1,:10],state[:,-1,32:35]]


def imagine_strategies(b,model,cfg,artifact,device,obs,past,tasks,estimate,clock):
    candidates=[];predictions=[];clones=[];names=[];rejected=[]
    for strategy in STRATEGIES:
        try:
            clone=tasks.strategy_candidate(strategy)
            action,prediction=coupled_candidates(b,model,cfg,artifact,device,obs,past,clone,estimate,clock,[PARAMETER])
            valid,reason=forecast_validity(prediction,artifact)
            if not valid[0]:raise ValueError(reason[0])
        except (ValueError,RuntimeError) as error:
            rejected.append(dict(strategy=strategy,reason=str(error)));continue
        candidates.append(action[0]);predictions.append(prediction);clones.append(clone);names.append(strategy)
    if not names:return None,None,clones,names,rejected
    return np.stack(candidates),{k:np.concatenate([p[k] for p in predictions]) for k in predictions[0]},clones,names,rejected


class TypedStrategySupervisor:
    observe=OnlineClearanceSupervisor.observe

    def __init__(self,checkpoint,experiment,out,obstacle,estimate,config):
        from collections import deque
        import h5py,bruce_hjepa as b
        self.b=b;self.out=Path(out);self.obstacle=obstacle;self.estimate=estimate;self.config=config
        self.model,self.cfg,self.artifact,self.device,_=b.load_checkpoint(Path(checkpoint))
        self.checkpoint_sha=b.digest(checkpoint)
        aux=torch.load(Path(checkpoint).parent/'probes.pt',map_location='cpu',weights_only=False)
        if aux['checkpoint_sha256']!=self.checkpoint_sha:raise ValueError('Stale strategy auxiliaries')
        self.goals=aux['goal_embeddings'];self.probes=aux['probes']
        with h5py.File(Path(experiment)/'data/bruce_train.h5') as f:self.train_actions=f['action'][:]
        self.pixels=deque(maxlen=9);self.proprio=deque(maxlen=9);self.actions=deque(maxlen=8)
        self.previous_time=None;self.decided=False;self.geometry_map=None
        self.head=None
        if getattr(config,'typed_outcome_probe',None):
            self.head=torch.load(config.typed_outcome_probe,map_location='cpu',weights_only=False)
            if self.head['checkpoint_sha256']!=self.checkpoint_sha:raise ValueError('Strategy readout/checkpoint mismatch')

    def decision_due(self,tasks):
        return tasks.plan_clock<=.02

    def choose(self,tasks,est,state,clock):
        if self.decided or tasks.plan is None or len(self.pixels)<9:return
        # Choose before the first COM transfer. Waiting until lift would
        # substitute a different transfer prefix from that used by the expert
        # and by the paired complete-option success/failure labels.
        if not self.decision_due(tasks):return
        started=time.perf_counter();obs=dict(pixels=np.asarray(self.pixels),proprio=np.asarray(self.proprio));past=np.asarray(self.actions)
        actions,predictions,clones,names,rejected=imagine_strategies(self.b,self.model,self.cfg,self.artifact,self.device,obs,past,tasks,self.estimate,clock)
        event=dict(clock=clock,plan_clock=tasks.plan_clock,strategies=names,rejected=rejected,
            future_physics_used=False,recorded_future_actions_used=False,checkpoint_sha256=self.checkpoint_sha,
            selected=None,supervised_outcome_readout=self.head is not None,
            short_dynamics_horizon_s=.24,complete_option_outcome_is_supervised=True)
        if names:
            from bruce_geometry_decoder import decode_latent_geometry
            geometry=dict(self.obstacle,width=tasks.config.obstacle_width,y_min=tasks.config.obstacle_y_min,y_max=tasks.config.obstacle_y_max)
            decoder=lambda z:decode_latent_geometry(z,self.cfg,self.artifact)
            cost,detail=self.b.candidate_cost(predictions,self.goals,self.probes,self.obstacle,decoder)
            risk,risk_detail=predicted_motor_risk(predictions[1],self.cfg,self.artifact);cost+=5*risk
            # Prefer the smaller nominal swing when predicted outcomes are
            # otherwise similar. This is a declared task-effort proxy, not a
            # learned success probability or measured mechanical energy.
            lift_cost=np.array([.05*(clone.plan.height/.06)**2 for clone in clones])
            cost+=lift_cost
            if self.geometry_map is not None:
                from hjepa_geometry_cost import map_cost
                penetration,_=map_cost(predictions[1],self.artifact,self.geometry_map)
                cost-=np.array([10*d['predicted_box_penetration_m']/max(geometry['height'],.001) for d in detail])
                cost+=30*penetration/max(geometry['height'],.005)
            outcome=None
            if self.head is not None:
                x=typed_features(predictions,self.cfg,self.artifact,geometry,names)
                logits=(x-self.head['mean'])/self.head['std']@self.head['coefficient']+self.head['intercept']
                outcome=1/(1+np.exp(-np.clip(logits,-30,30)));cost+=5*(1-outcome)
            support=self.b.support_check(actions,self.train_actions);permitted=np.array([x['passed'] for x in support])
            scores,hierarchy=top_down_score(self.model,predictions,self.goals,np.where(permitted,cost,1e6),self.device,
                hierarchical=not self.config.hjepa_no_hierarchy,alignment='trained_overlap')
            if permitted.any():
                selected=int(np.argmin(scores));tasks.commit_strategy(clones[selected],names[selected],clock);event['selected']=names[selected]
            event.update(scores=scores.tolist(),permitted=permitted.tolist(),support=support,hierarchy=hierarchy,
                outcome_scores=None if outcome is None else outcome.tolist(),motor_risk=risk_detail,
                nominal_swing_height_cost=lift_cost.tolist(),effort_proxy_is_not_energy=True)
            np.savez_compressed(self.out/'typed_strategy_imagination.npz',**obs,past_actions=past,candidates=actions,
                **{f'level{k}':v for k,v in predictions.items()})
        if event['selected'] is None:
            event['existing_reference_retained']=True
            event['reference_retained_strategy']=getattr(tasks,'default_strategy','cross')
        event['wall_s']=time.perf_counter()-started
        (self.out/'typed_strategy_decision.json').write_text(json.dumps(event,indent=2)+'\n')
        print('TYPED_STRATEGY',json.dumps(event),flush=True);self.decided=True

    def adjust(self,command,tasks):return command
