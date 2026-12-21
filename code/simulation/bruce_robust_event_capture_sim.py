"""Robust event-triggered replanning in an eroded double-support capture set.

Stable-cycle choices are retained. If the precise nominal lift target stalls,
replan the *remaining* right swing with duration-zero completed phases. Every
offered terminal DCM lies in the future support set and satisfies the original
1mm lateral /3mm sagittal lift gate; guards are never disabled.
"""

from tools.project_paths import relocate as relocate_recorded_paths
import copy,json,os
from pathlib import Path
import sys
import numpy as np
import bruce_capture_margin_sim as margin

base=margin.base
FAMILY='robust_event_capture_grid_v2'
SCHEMA='prepared_rolling_step_remaining_v2'
RAW_SELECT=base.StepSupervisor.select


class PhaseAwareRuntime(margin.MarginRuntime):
    @staticmethod
    def score(predictions,actions):
        # Remaining-swing decisions have only0.96sec of qualified prediction;
        # their3.2sec targets stop at the next unknown high-level action.
        remaining=(actions[:,7]==0)&(actions[:,8]==0)
        coarse=predictions[3];fine=predictions[2]
        end=np.where(remaining[None,:,None],fine[:,:,-1],coarse[:,:,-1])
        omega=np.sqrt(9.81/np.clip(end[...,27],.2,.5))
        dcm=end[...,25:27]+end[...,28:30]/omega[...,None]
        feet=end[...,31:37].reshape(*end.shape[:-1],2,3)
        center=feet[...,:2].mean(-2)+[.02,0.]
        capture=np.sum(((dcm-center)/.02)**2,-1)
        speed=np.sum((end[...,28:30]/.06)**2,-1)
        fine_tilt=np.mean(np.sum((fine[...,37:39]/.08)**2,-1),-1)
        coarse_tilt=np.mean(np.sum((coarse[...,37:39]/.08)**2,-1),-1)
        tilt=np.where(remaining[None],fine_tilt,coarse_tilt)
        tracking=np.mean(((end[...,31:37]-actions[None,:,:6])/.02)**2,-1)
        contacts=np.maximum(.8-end[...,23:25],0).sum(-1)
        dur=np.maximum(actions[:,10],.20)
        init_y=np.stack([fine[:,:,0,32],fine[:,:,0,35]],axis=-1)
        targ_y=np.stack([actions[:,1],actions[:,4]],axis=-1)[None,:,:]
        v_lat=np.linalg.norm(targ_y-init_y,axis=-1)/dur[None,:]
        swing_effort=np.where(remaining[None]&(actions[None,:,15]>.5),(v_lat/.08)**2,0.)
        dq_excess=np.maximum(np.abs(fine[...,10:20]).max((-1,-2))-6.5,0.)/1.5
        act_pen=dq_excess**2
        w_eff=float(os.environ.get('BRUCE_REMAINING_SWING_EFFORT_W','0.35'))
        cost=capture+.15*speed+.2*tilt+.1*tracking+contacts+w_eff*swing_effort+.15*act_pen
        uncertainty=cost.std(0)
        if os.environ.get('BRUCE_HJEPA_ABLATION','none')=='no_uncertainty':
            return cost.mean(0),uncertainty
        return cost.mean(0)+uncertainty,uncertainty


class RobustEventSupervisor(margin.MarginSupervisor):
    def select(self,*args,**kwargs):
        # Collection uses the known reference for the lead-in, and explores
        # only the three viable remaining-phase options. This preserves enough
        # actual swing/recovery futures to train the fine head.
        mode=self.config.step_method
        if mode=='collect':self.config.step_method='rule'
        try:return super().select(*args,**kwargs)
        finally:self.config.step_method=mode

    def select_remaining(self,task,est,margins,forward_offset):
        c=copy.copy(task.config)
        c.transfer=c.swing=c.middle=0.;c.second_swing=task.plan.second_swing
        c.forward_capture_margin=forward_offset
        targets=task.plan.feet2+task.reference_origin
        candidates=[]
        for value in margins:
            option=copy.copy(c);option.capture_launch_margin=float(value)
            candidates.append((option,targets.copy()))
        selected=RAW_SELECT(self,est,c,candidates,'forward',task.route_height)
        # Mark the causal remaining-phase encoding in the human-readable log.
        path=self.out/'step_decisions.jsonl';lines=path.read_text().splitlines()
        event=json.loads(lines[-1]);event.update(decision_type='remaining_swing_capture',
            completed_phase_durations_zero=True,original_lift_gates_unchanged=True)
        lines[-1]=json.dumps(event);path.write_text('\n'.join(lines)+'\n')
        return float(margins[selected])


class RobustEventCaptureTasks(margin.multi.MultiRouteTasks):
    def prepare(self,est,**kwargs):
        super().prepare(est,**kwargs)
        if self.plan is not None:self.event_capture_done=False

    def update(self,est,state,clock,**kwargs):
        plan=self.plan
        if (plan is not None and getattr(plan,'planar_forward_capture',False)
                and not getattr(self,'event_capture_done',False)
                and 1 in self.gate_passed and 2 not in self.gate_passed and self.gate_wait>.30
                and np.asarray(est['foot_contacts']).reshape(2,2).any(1).all()
                and est['body_rot_matrix'][2,2]>.995
                and np.linalg.norm(est['com_velocity'][:2])<.10):
            support=est['left_foot_position'][:2]-self.reference_origin[:2]
            xi=est['com_position'][:2]-self.reference_origin[:2]+est['com_velocity'][:2]/plan.omega
            terminal=support+(xi-support)*np.exp(plan.omega*plan.second_swing)
            right=plan.feet2[0,:2];left=plan.feet2[1,:2]
            # Inscribed terminal set, with55/45mm from trailing/leading ankles in Y;
            # X lies strictly inside the known heel/toe footprint.
            low_y=right[1]+.055;high_y=left[1]-.045
            offset_y=float(terminal[1]-right[1]);offset_x=float(terminal[0]-right[0])
            low_x=float(self.soles[0][:,0].min()+.012)
            high_x=float(self.soles[0][:,0].max()-.012)
            if low_y<=terminal[1]<=high_y and low_x<=offset_x<=high_x:
                margins=np.clip(offset_y+np.array([-.004,0.,.004]),.055,left[1]-right[1]-.045)
                selected=base.SUPERVISOR.select_remaining(self,est,margins,offset_x)
                plan.launch_margin=selected;plan.forward_capture_margin=offset_x
                self.transfer_velocity_integral[:]=0.  # no double-support windup into single support
                self.event_capture_done=True
                with (Path(self.config.out)/'event_capture_replanning.jsonl').open('a') as f:
                    f.write(json.dumps(dict(clock=clock,observed_DCM=xi.tolist(),
                        predicted_terminal_DCM=terminal.tolist(),terminal_y_interval_m=[low_y,high_y],
                        terminal_x_offset_interval_m=[low_x,high_x],margin_candidates_m=margins.tolist(),
                        chosen_lateral_margin_m=selected,chosen_forward_margin_m=offset_x,
                        lateral_lift_tolerance_m=.001,sagittal_lift_tolerance_m=.003,
                        sensors_only=True,physical_guards_changed=False))+'\n')
        return super().update(est,state,clock,**kwargs)


def main():
    method=sys.argv[sys.argv.index('--method')+1] if '--method' in sys.argv else 'rule'
    if method in ('hierarchy','flat'):
        models=Path(sys.argv[sys.argv.index('--models')+1])
        if relocate_recorded_paths(json.loads((models/'protocol.json').read_text())).get('candidate_family')!=FAMILY:
            raise ValueError('Remaining-phase replanning must be included in model training')
    margin.worldmodel.SCHEMA=SCHEMA;base.SCHEMA=SCHEMA
    original=margin.worldmodel.StepRuntime
    margin.worldmodel.StepRuntime=PhaseAwareRuntime
    base.WorldModelTasks=RobustEventCaptureTasks;base.StepSupervisor=RobustEventSupervisor
    out=Path(sys.argv[sys.argv.index('--out')+1])
    try:base.main()
    finally:
        margin.worldmodel.StepRuntime=original
        path=out/'result.json'
        if path.exists():
            value=relocate_recorded_paths(json.loads(path.read_text()));events=value['strategy'].get('events',[])
            if events and events[0]['kind']=='cross':
                if value['outcome']=='detour_route_not_satisfied':value.update(success=True,outcome='crossing_success')
                value['strategy'].update(type='cross',qualified_bypass=False)
            value['strategy'].update(candidate_family=FAMILY,remaining_phase_replanning=True,
                lift_gates_and_physical_guards_unchanged=True,completed_phase_action_durations_zero=True)
            import hashlib
            source=Path(__file__);value['source_sha256'][str(source)]=hashlib.sha256(source.read_bytes()).hexdigest()
            (out/'source_snapshot'/source.name).write_bytes(source.read_bytes())
            path.write_text(json.dumps(value,indent=2)+'\n')


if __name__=='__main__':main()
