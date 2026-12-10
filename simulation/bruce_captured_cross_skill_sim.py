"""Replan the trailing foot from the actual first touchdown capture state.

The old nominal second-lift DCM can become obsolete after adaptive first
landing. Replace the remaining task with a capturable foothold, keep the
original strict gates and execute through NativeCrossingTasks and native WBC.
"""

from tools.project_paths import relocate as relocate_recorded_paths
import copy,hashlib,json,sys
from pathlib import Path
import numpy as np
import bruce_adaptive_cross_skill_sim as a


class CapturedCrossTasks(a.AdaptiveCrossTasks):
    def update(self,est,state,clock,**kwargs):
        plan=self.plan
        if (getattr(self,'selected_route',None)=='cross' and plan is not None):
            plan.causal_launch=dict(com=est['com_position']-self.reference_origin,
                velocity=est['com_velocity'].copy(),support=est['left_foot_position']-self.reference_origin,clock=clock)
            if 1 in self.gate_passed and 2 not in self.gate_passed and not getattr(self,'cross_capture_done',False):
                contacts=np.asarray(est['foot_contacts']).reshape(2,2).any(1)
                if contacts.all() and est['body_rot_matrix'][2,2]>.985:
                    self.replan_trailing_foot(est,clock)
        return super().update(est,state,clock,**kwargs)

    def replan_trailing_foot(self,est,clock):
        plan=self.plan;c=self.config;origin=self.reference_origin
        feet=a.e.margin.multi.anchors_from_est(est)-origin
        support=est['left_foot_position'][:2]-origin[:2]
        xi=est['com_position'][:2]-origin[:2]+est['com_velocity'][:2]/plan.omega
        terminal=support+(xi-support)*np.exp(plan.omega*plan.second_swing)
        near_far=c.near+c.depth-origin[0]
        target_x=float(np.clip(terminal[0]-.02,near_far+.05,feet[1,0]+.075))
        if not near_far+.05<=target_x<=feet[0,0]+.29:return
        if not target_x-.025<=terminal[0]<=target_x+.04:return
        candidates=[]
        for margin in (.055,.065,.075):
            targets=feet.copy();targets[0,:2]=[target_x,terminal[1]-margin]
            separation=feet[1,1]-targets[0,1]
            if not .045<=separation<=.19:return
            if not targets[0,1]+.025<=terminal[1]<=feet[1,1]-.025:return
            option=copy.copy(c);option.transfer=option.swing=option.middle=0.
            option.second_swing=plan.second_swing;option.capture_launch_margin=margin
            option.forward_capture_margin=float(terminal[0]-target_x)
            candidates.append((option,targets+origin))
        supervisor=a.e.base.SUPERVISOR
        selected=a.e.RAW_SELECT(supervisor,est,candidates[1][0],candidates,'cross',self.route_height)
        chosen,world_targets=candidates[selected];local=world_targets-origin
        plan.feet1[1]=local[1];plan.feet2=local
        plan.launch_margin=chosen.capture_launch_margin;plan.forward_capture_margin=chosen.forward_capture_margin
        self.landing=None;self.transfer_velocity_integral[:]=0.;self.cross_capture_done=True
        path=supervisor.out/'step_decisions.jsonl';lines=path.read_text().splitlines();event=json.loads(lines[-1])
        event.update(decision_type='remaining_cross_capture',completed_phase_durations_zero=True,physical_guards_changed=False)
        lines[-1]=json.dumps(event);path.write_text('\n'.join(lines)+'\n')
        with (supervisor.out/'cross_capture_replanning.jsonl').open('a') as f:
            f.write(json.dumps(dict(clock=clock,observed_DCM=xi.tolist(),support=support.tolist(),
                predicted_terminal_DCM=terminal.tolist(),targets=world_targets.tolist(),
                chosen=selected,lateral_margin=chosen.capture_launch_margin,forward_margin=chosen.forward_capture_margin,
                strict_lift_gates_unchanged=True,no_pose_or_force_injection=True))+'\n')


if __name__=='__main__':
    a.AdaptiveCrossTasks=CapturedCrossTasks;a.FAMILY='captured_cross_skill_grid_v1'
    out=Path(sys.argv[sys.argv.index('--out')+1])
    try:a.main()
    finally:
        path=out/'result.json'
        if path.exists():
            r=relocate_recorded_paths(json.loads(path.read_text()));r['strategy']['measured_first_touchdown_trailing_replan']=True
            source=Path(__file__);r['source_sha256'][str(source)]=hashlib.sha256(source.read_bytes()).hexdigest()
            (out/'source_snapshot'/source.name).write_bytes(source.read_bytes());path.write_text(json.dumps(r,indent=2)+'\n')
