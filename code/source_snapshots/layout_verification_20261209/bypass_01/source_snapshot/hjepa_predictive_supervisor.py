"""Offline physics MPC with model-predicted feedback and learned subgoals."""
from collections import deque
import itertools
import json
from pathlib import Path
import time
import numpy as np
import torch
import h5py

from hjepa_online_clearance import OnlineClearanceSupervisor,propose
from hjepa_predictive_feedback import coupled_candidates,predicted_motor_risk,top_down_score,bias_command,lift_selection_due,ImaginedStateInvalid,forecast_validity
from hjepa_geometry_cost import latent_proprio,map_cost


class PredictiveSupervisor:
    observe=OnlineClearanceSupervisor.observe

    def __init__(self,checkpoint,experiment,out,obstacle,estimate,config):
        import bruce_hjepa as b
        self.b=b;self.out=Path(out);self.obstacle=obstacle;self.estimate=estimate;self.config=config
        self.model,self.cfg,self.artifact,self.device,_=b.load_checkpoint(Path(checkpoint))
        if not self.cfg.get('bruce_identity_proprio',False):raise ValueError('Observable-pose checkpoint required')
        self.checkpoint_sha=b.digest(checkpoint)
        aux=torch.load(Path(checkpoint).parent/'probes.pt',map_location='cpu',weights_only=False)
        if aux['checkpoint_sha256']!=self.checkpoint_sha:raise ValueError('Stale auxiliary goals')
        self.goals=aux['goal_embeddings'];self.probes=aux['probes']
        with h5py.File(Path(experiment)/'data/bruce_train.h5') as f:self.train_actions=f['action'][:]
        self.pixels=deque(maxlen=9);self.proprio=deque(maxlen=9);self.actions=deque(maxlen=8)
        self.previous_time=None;self.last_choice=-1e6;self.decisions=[];self.lift_selected=False
        self.target_bias=np.zeros(2);self.geometry_map=None
        self.execution_mode=getattr(config,'hjepa_execution_mode','continuous');self.committed_option=None
        self.outcome_probe=None
        if getattr(config,'hjepa_outcome_probe',None):
            if self.execution_mode!='option':raise ValueError('Outcome readout is validated only for the committed expert option bank')
            from hjepa_option_outcome import OptionOutcomeProbe
            self.outcome_probe=OptionOutcomeProbe(config.hjepa_outcome_probe,self.checkpoint_sha)
        self.proposal=None
        if getattr(config,'hjepa_proposal',None):
            from hjepa_proposal import ProposalRanker
            self.proposal=ProposalRanker(config.hjepa_proposal)
            teacher_sha=self.proposal.artifact.get('teacher_checkpoint_sha256')
            if teacher_sha is not None and teacher_sha!=self.checkpoint_sha:raise ValueError('Proposal/checkpoint mismatch')
        self.coarse_steps=round(getattr(config,'hjepa_coarse_horizon',.24)/.02)
        self.state_decoders=None
        if self.coarse_steps==48:
            trained=int(self.cfg[f'level{self.model.num_levels}'].wm.rollout_n)*2**(self.model.num_levels-1)
            if trained<48:raise ValueError('0.96s horizon requires a matched long-horizon training profile')
            if self.model.num_levels==3:
                decoded=torch.load(Path(checkpoint).parent/'hierarchy_state_decoders.pt',map_location='cpu',weights_only=False)
                if decoded['checkpoint_sha256']!=self.checkpoint_sha:raise ValueError('Coarse state readout/checkpoint mismatch')
                self.state_decoders=decoded['decoders']
        self.dynamics_screen=None
        if config.hjepa_dynamics_screen:
            from predictive_dynamics_screen import PredictiveDynamicsScreen
            self.dynamics_screen=PredictiveDynamicsScreen(mass_scale=1.06,friction=.6,voltage=config.battery_voltage)

    def retain_reference(self,clock,t,parameters,started,monitoring,reason,rejected=None):
        self.last_choice=clock
        self.decisions.append(dict(clock_s=clock,plan_clock_s=t,selected_index=None,parameters=parameters,
            scores=[1e6]*len(parameters),permitted=[False]*len(parameters),monitoring_only=monitoring,
            inference_wall_s=time.perf_counter()-started,reason=reason,rejected_forecasts=rejected,
            actual_motor_fault=False,existing_reference_retained=True,checkpoint_sha256=self.checkpoint_sha))
        self.b.save_json(self.out/'hjepa_mpc.json',dict(decisions=self.decisions,predictive_feedback=True,checkpoint_sha256=self.checkpoint_sha))

    def choose(self,tasks,est,state,clock):
        if tasks.plan is None or len(self.pixels)<9:return
        if tasks.plan_clock<max(0.,tasks.plan.ends[0]-.10)-1e-8:return
        interval=self.config.hjepa_replanning_interval
        if getattr(self.config,'hjepa_candidate_mode','full')=='adaptive':
            # Reuse the last model-selected reference only while the measured
            # robot is quiet in double support. Moving phases retain 80ms MPC.
            quiet=np.max(abs(self.proprio[-1][10:20]))<.15 and np.linalg.norm(self.proprio[-1][24:27])<.08
            if quiet and (tasks.plan_clock>tasks.plan.ends[3] or tasks.plan_clock<tasks.plan.ends[0]-.1):interval*=2
        if clock-self.last_choice<interval-1e-8:return
        t=tasks.plan_clock
        prelift=lift_selection_due(t,tasks.plan.ends[0],interval,tasks.config.feedback_prediction_ms,self.lift_selected)
        clearances=(.01,.02,.04) if prelift else (None,)
        parameters=[dict(clearance=c,bias=[x,y]) for c,x,y in itertools.product(clearances,(-.02,0.,.02),(-.02,0.,.02))]
        monitoring=self.execution_mode=='option' and self.committed_option is not None
        if self.execution_mode=='option':
            from hjepa_option_outcome import EXPERT_OPTIONS
            if monitoring:parameters=[dict(clearance=None,bias=self.committed_option['bias'])]
            elif prelift:parameters=[dict(q) for q in EXPERT_OPTIONS]
            else:return
        obs=dict(pixels=np.asarray(self.pixels),proprio=np.asarray(self.proprio));past=np.asarray(self.actions)
        started=time.perf_counter()
        proposal_record=None
        proposal_prelift_ok=self.proposal is not None and self.execution_mode=='option' and self.proposal.artifact.get('option_bank') is not None
        if self.proposal is not None and len(parameters)>1 and (not prelift or proposal_prelift_ok) and getattr(self.config,'hjepa_candidate_mode','full') in ('proposal','adaptive'):
            geometry=dict(self.obstacle,width=self.config.obstacle_width)
            indices,proposal_scores=self.proposal.shortlist(obs['proprio'][-1],t,geometry,parameters,self.target_bias)
            proposal_record=dict(full_bank=parameters,shortlist=indices,predicted_teacher_scores=proposal_scores)
            parameters=[parameters[i] for i in indices]
        effective_steps=self.coarse_steps;coarse_rejection=None
        try:
            candidates,predictions=coupled_candidates(self.b,self.model,self.cfg,self.artifact,self.device,
                obs,past,tasks,self.estimate,clock,parameters,horizon=effective_steps,state_decoders=self.state_decoders)
        except ImaginedStateInvalid as error:
            coarse_rejection=str(error);effective_steps=12
            try:
                if self.coarse_steps==12:raise
                candidates,predictions=coupled_candidates(self.b,self.model,self.cfg,self.artifact,self.device,
                    obs,past,tasks,self.estimate,clock,parameters,horizon=12)
            except ImaginedStateInvalid:
                self.retain_reference(clock,t,parameters,started,monitoring,'Imagined state rejected: '+coarse_rejection)
                return
        valid,reasons=forecast_validity(predictions,self.artifact)
        rejected=[dict(parameter=p,reason=r) for p,r in zip(parameters,reasons) if r is not None]
        if not valid.any():
            self.retain_reference(clock,t,parameters,started,monitoring,'No usable forecast; existing expert reference retained',rejected)
            return
        if not valid.all():
            parameters=[p for p,keep in zip(parameters,valid) if keep]
            candidates=candidates[valid];predictions={k:v[valid] for k,v in predictions.items()}
        support=self.b.support_check(candidates,self.train_actions)
        from bruce_geometry_decoder import decode_latent_geometry
        decoder=lambda z:decode_latent_geometry(z,self.cfg,self.artifact)
        fine_predictions={level:values[:,:12//2**(level-1)] for level,values in predictions.items()}
        cost,details=self.b.candidate_cost(fine_predictions,self.goals,self.probes,self.obstacle,decoder)
        risk,risk_records=predicted_motor_risk(fine_predictions[1],self.cfg,self.artifact)
        p=latent_proprio(fine_predictions[1],self.artifact)
        terminal=t>=tasks.plan.ends[3]-.05
        if terminal:
            # World-model-predicted residual motion is a landing objective.
            cost+=10*np.mean(np.sum(p[:,:,27:30]**2,axis=-1),axis=-1)
        geometry_penetration=None
        if self.geometry_map is not None:
            geometry_penetration,bounds=map_cost(fine_predictions[1],self.artifact,self.geometry_map)
            # Replace the rectangular-envelope collision term by the measured
            # footprint query. This matters for gaps, ramps and diagonal bars.
            cost-=np.array([10*x['predicted_box_penetration_m']/max(self.obstacle['height'],.001) for x in details])
            cost+=30*geometry_penetration/max(self.obstacle['height'],.005)
        if not self.config.hjepa_no_risk:cost+=5*risk
        outcome_probability=None
        if self.outcome_probe is not None and not self.config.hjepa_no_risk:
            outcome_parameters=[dict(q,clearance=self.committed_option['clearance']) if q['clearance'] is None else q for q in parameters]
            outcome_probability=self.outcome_probe.success_probability(fine_predictions,self.cfg,self.artifact,
                dict(self.obstacle,width=self.config.obstacle_width),outcome_parameters)
            cost+=5*(1-outcome_probability)
        biases=np.asarray([x['bias'] for x in parameters])
        cost+=.05*np.sum((biases-self.target_bias)**2,axis=1)/.02**2
        cost+=np.asarray([0 if x['clearance'] is None else .01*(x['clearance']/.02)**2 for x in parameters])
        permitted=np.array([x['passed'] for x in support])
        # Experimental inference always records unsupported candidates. It
        # never bypasses the actual motor/contact/attitude guards.
        cost=np.where(permitted,cost,1e6)
        scores,hierarchy=top_down_score(self.model,predictions,self.goals,cost,self.device,
            hierarchical=not self.config.hjepa_no_hierarchy,alignment=getattr(self.config,'hjepa_subgoal_alignment','legacy80ms'))
        dynamics={}
        if self.dynamics_screen is not None and not self.config.hjepa_no_risk:
            shortlist=[int(i) for i in np.argsort(scores) if permitted[i]][:3]
            accepted=np.zeros(len(parameters),dtype=bool)
            for i in shortlist:
                screening=self.dynamics_screen.evaluate(obs['proprio'][-1],p[i],candidates[i,:12],
                    dose=getattr(self,'measured_torque_dose',None),burst=getattr(self,'measured_burst_seconds',None))
                dynamics[str(i)]=screening;accepted[i]=screening['feasible']
            permitted&=accepted;scores=np.where(permitted,scores,1e6)
        selected=int(np.argmin(scores)) if permitted.any() else None
        if selected is not None:
            self.target_bias=np.asarray(parameters[selected]['bias'])
            if parameters[selected]['clearance'] is not None:
                tasks.plan.height=tasks.config.height+parameters[selected]['clearance'];self.lift_selected=True
                if self.execution_mode=='option':self.committed_option=dict(parameters[selected])
        event=dict(clock_s=clock,plan_clock_s=t,phase='landing' if terminal else 'crossing',
            selected_index=selected,parameters=parameters,scores=scores.tolist(),
            permitted=permitted.tolist(),motor_risk=risk_records,hierarchy=hierarchy,
            inverse_dynamics_screen=dynamics,rejected_forecasts=rejected,
            geometry_penetration_m=None if geometry_penetration is None else geometry_penetration.tolist(),
            horizon_s=effective_steps*.02,requested_horizon_s=self.coarse_steps*.02,coarse_rejection=coarse_rejection,
            fine_risk_horizon_s=.24,execute_s=interval,checkpoint_sha256=self.checkpoint_sha,
            proposal=proposal_record,
            state_feedback_levels=[1,2,3] if self.state_decoders is not None and effective_steps==48 else [1],
            predicted_horizons_s={str(k):v.shape[1]*.02*2**(k-1) for k,v in predictions.items()},
            repeated_fine_rollout_removed=True,
            execution_mode=self.execution_mode,monitoring_only=monitoring,
            selected_option_success_score=None if outcome_probability is None else outcome_probability.tolist(),
            future_observations_used=False,recorded_future_commands_used=False,
            task_generation='predicted-state feedback with predicted contact/DCM gating',
            obstacle_geometry_source=self.config.geometry_source,hardware_actuated=False,
            inference_wall_s=time.perf_counter()-started)
        self.decisions.append(event);self.last_choice=clock
        number=len(self.decisions)
        np.savez_compressed(self.out/f'hjepa_mpc_{number:04d}.npz',**obs,past_actions=past,
            candidates=candidates,**{f'level{k}':v for k,v in predictions.items()})
        self.b.save_json(self.out/'hjepa_mpc.json',dict(decisions=self.decisions,
            predictive_feedback=True,post_landing_planning=True,checkpoint_sha256=self.checkpoint_sha))
        print('HJEPA_MPC',json.dumps(dict(clock_s=clock,selected=selected,
            parameter=None if selected is None else parameters[selected],wall_s=event['inference_wall_s'])),flush=True)

    def adjust(self,command,tasks):
        return bias_command(command,tasks,self.target_bias)
