"""Offline multi-rate state-risk MPC over the unchanged v4 native WBC.

Unlike the earlier experiment, long forecasts enter physical risk scoring,
including landing/contact/capture risk. No whole-option outcome head is used.
"""

from tools.project_paths import relocate as relocate_recorded_paths
import copy,hashlib,json,sys,time
from pathlib import Path
import h5py,numpy as np,torch
import run_typed_strategy_sim as worker
from run_late_strategy_sim import LateForcedSelector,SharedTransferTasks
from hjepa_online_clearance import OnlineClearanceSupervisor
from hjepa_predictive_feedback import coupled_candidates,lift_selection_due,bias_command,top_down_score
from landing_forecast_risk import observed_forecast,risk

BIAS_BANK=[[0.,0.],[-.02,0.],[.02,0.],[0.,-.02],[0.,.02]]


class HeightSelector(LateForcedSelector):
    def choose(self,tasks,est,state,clock):
        if self.done or tasks.plan is None:return
        if not lift_selection_due(tasks.plan_clock,tasks.plan.ends[0],.08,tasks.config.feedback_prediction_ms):return
        desired='cross' if tasks.config.height<=.045 else 'bypass'
        try:clone=tasks.strategy_candidate(desired)
        except ValueError:desired='cross';clone=tasks.strategy_candidate(desired)
        tasks.commit_strategy(clone,desired,clock);self.done=True
        (self.out/'typed_strategy_decision.json').write_text(json.dumps(dict(selected=desired,method='observed_height_rule',
            observed_height_m=tasks.config.height,threshold_m=.045,clock=clock,world_model_used=False),indent=2)+'\n')


class LandingSupervisor:
    observe=OnlineClearanceSupervisor.observe

    def __init__(self,checkpoint,experiment,out,obstacle,estimate,config):
        from collections import deque
        import bruce_hjepa as b
        self.b=b;self.model,self.cfg,self.artifact,self.device,_=b.load_checkpoint(checkpoint)
        self.sha=b.digest(checkpoint);self.out=Path(out);self.estimate=estimate;self.config=config
        aux=torch.load(Path(checkpoint).parent/'landing_auxiliary.pt',map_location='cpu',weights_only=False)
        if aux['checkpoint_sha256']!=self.sha or not aux['train_only_fit']:raise ValueError('Auxiliary provenance failure')
        self.goals=aux['goal_embeddings'];self.decoders=aux['state_decoders'] if self.model.num_levels>1 else None
        self.horizon=int(getattr(config,'landing_horizon_steps',48));self.interval=.24
        self.pixels=deque(maxlen=9);self.proprio=deque(maxlen=9);self.actions=deque(maxlen=8)
        self.previous_time=None;self.geometry_map=None;self.decided=False;self.strategy=None
        self.target_bias=np.zeros(2);self.last_clock=-100.;self.events=[]
        with h5py.File(Path(experiment)/'data/bruce_train.h5') as f:self.train_actions=f['action'][:]
        torch.set_num_threads(2)

    def choose(self,tasks,est,state,clock):
        if tasks.plan is None or len(self.pixels)<9:return
        if not self.decided:
            if not lift_selection_due(tasks.plan_clock,tasks.plan.ends[0],.08,tasks.config.feedback_prediction_ms):return
        elif clock-self.last_clock<self.interval-1e-8:return
        quiet=bool(np.max(abs(self.proprio[-1][10:20]))<.15 and np.linalg.norm(self.proprio[-1][24:27])<.10
            and (self.proprio[-1][30:32]>.5).all())
        if self.decided and tasks.terminal is not None and quiet:
            self.target_bias[:]=0.;return
        started=time.perf_counter();prelift=not self.decided
        obs=dict(pixels=np.asarray(self.pixels),proprio=np.asarray(self.proprio));past=np.asarray(self.actions)
        names=('cross','bypass') if prelift else (self.strategy,)
        candidates=[];reject=[];archives={};geometry=dict(height=tasks.config.height,near=tasks.config.near,depth=tasks.config.depth)
        for name in names:
            try:clone=tasks.strategy_candidate(name) if prelift else copy.deepcopy(tasks)
            except ValueError as error:reject.append(dict(strategy=name,reason=str(error)));continue
            params=[dict(clearance=None,bias=value) for value in BIAS_BANK]
            effective=self.horizon;coarse_error=None
            try:
                actions,prediction=coupled_candidates(self.b,self.model,self.cfg,self.artifact,self.device,obs,past,
                    clone,self.estimate,clock,params,horizon=effective,state_decoders=self.decoders)
            except (ValueError,RuntimeError) as error:
                if self.horizon==12:reject.append(dict(strategy=name,reason=str(error)));continue
                coarse_error=str(error);effective=12
                try:actions,prediction=coupled_candidates(self.b,self.model,self.cfg,self.artifact,self.device,obs,past,
                    clone,self.estimate,clock,params,horizon=12)
                except (ValueError,RuntimeError) as second:reject.append(dict(strategy=name,reason=str(second),coarse_error=coarse_error));continue
            observed,times=observed_forecast(prediction,self.artifact,self.decoders,effective)
            support=self.b.support_check(actions,self.train_actions);costs=[];detail=[]
            for i,p in enumerate(observed):
                try:
                    if not support[i]['passed']:raise ValueError('Task candidate outside observed support guard')
                    cost,d=risk(p,times,self.estimate,clock,self.geometry_map,geometry)
                    smooth=.05*float(np.sum((np.asarray(BIAS_BANK[i])-self.target_bias)**2)/.02**2)
                    cost+=smooth+(2. if coarse_error is not None else 0.)
                    d.update(smooth_bias_cost=smooth,coarse_rejection=coarse_error)
                except (ValueError,RuntimeError) as error:cost=1e6;d=dict(rejected=str(error))
                costs.append(cost);detail.append(d)
            hierarchical=self.model.num_levels==3 and self.horizon==48
            scores,hierarchy=top_down_score(self.model,prediction,self.goals,np.asarray(costs),self.device,
                hierarchical=hierarchical,alignment='trained_overlap')
            for i,score in enumerate(scores):
                candidates.append(dict(strategy=name,bias=BIAS_BANK[i],score=float(score),risk=detail[i],
                    usable=costs[i]<1e6,clone=clone if prelift else None,effective_horizon_s=effective*.02))
            archives[name+'_actions']=actions;archives[name+'_observed_states']=observed;archives[name+'_times']=times
        available=[c for c in candidates if c['usable']]
        selected=min(available,key=lambda c:c['score']) if available else None
        if prelift:
            if selected is not None:
                self.strategy=selected['strategy'];tasks.commit_strategy(selected['clone'],self.strategy,clock)
            else:self.strategy=tasks.default_strategy
            self.decided=True
            (self.out/'typed_strategy_decision.json').write_text(json.dumps(dict(selected=self.strategy,
                selected_by_model=selected is not None,existing_reference_retained=selected is None,
                reference_retained_strategy=self.strategy if selected is None else None,
                method='multi_rate_physical_risk_mpc',clock=clock,checkpoint_sha256=self.sha,
                requested_horizon_s=self.horizon*.02,supervised_outcome_readout=False,
                future_physics_used=False,recorded_future_actions_used=False),indent=2)+'\n')
        if selected is not None:self.target_bias=np.asarray(selected['bias'],dtype=float)
        else:self.target_bias[:]=0.
        for c in candidates:c.pop('clone',None)
        event=dict(clock=clock,plan_clock=tasks.plan_clock,prelift=prelift,candidates=candidates,rejected=reject,
            selected_strategy=None if selected is None else selected['strategy'],selected_bias=self.target_bias.tolist(),
            requested_horizon_s=self.horizon*.02,selected_effective_horizon_s=None if selected is None else selected['effective_horizon_s'],
            checkpoint_sha256=self.sha,full_horizon_state_risk_used=True,supervised_outcome_head=False,
            future_physics_used=False,recorded_future_actions_used=False,wall_s=time.perf_counter()-started)
        self.events.append(event);self.last_clock=clock
        np.savez_compressed(self.out/f'landing_imagination_{len(self.events):03d}.npz',**obs,past_actions=past,**archives)
        (self.out/'landing_mpc.json').write_text(json.dumps(dict(events=self.events),indent=2)+'\n')
        print('LANDING_MPC',json.dumps(dict(clock=clock,selected=event['selected_strategy'],bias=event['selected_bias'],wall_s=event['wall_s'])),flush=True)

    def adjust(self,command,tasks):return bias_command(command,tasks,self.target_bias)


if __name__=='__main__':
    import hjepa_typed_strategy
    hjepa_typed_strategy.TypedStrategySupervisor=LandingSupervisor
    worker.TypedStrategyTasks=SharedTransferTasks;worker.RuleSelector=HeightSelector
    out=Path(sys.argv[sys.argv.index('--out')+1])
    paths=[Path(__file__),Path(__file__).with_name('landing_forecast_risk.py')];snapshots={p:p.read_bytes() for p in paths}
    try:worker.main()
    finally:
        if (out/'result.json').exists():
            r=relocate_recorded_paths(json.loads((out/'result.json').read_text()));r['strategy']['decision_profile']='v4_low_level_multi_rate_state_risk_mpc'
            for path,data in snapshots.items():
                r['source_sha256'][str(path)]=hashlib.sha256(data).hexdigest();(out/'source_snapshot'/path.name).write_bytes(data)
            (out/'result.json').write_text(json.dumps(r,indent=2)+'\n')
