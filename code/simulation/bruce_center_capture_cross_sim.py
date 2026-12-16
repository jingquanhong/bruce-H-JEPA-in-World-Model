"""Observed touchdown replan with bounded trailing swing timing and foothold."""

from tools.project_paths import relocate as relocate_recorded_paths
import copy,hashlib,json,sys
from pathlib import Path
import numpy as np
import bruce_captured_cross_skill_sim as captured
import bruce_recovered_cross_skill_sim as recovered
a=captured.a


class CenterCaptureCrossTasks(recovered.RecoveredCrossTasks):
    def replan_trailing_foot(self,est,clock):
        plan=self.plan;c=self.config;origin=self.reference_origin
        feet=a.e.margin.multi.anchors_from_est(est)-origin
        support=est['left_foot_position'][:2]-origin[:2]
        xi=est['com_position'][:2]-origin[:2]+est['com_velocity'][:2]/plan.omega
        far=c.near+c.depth-origin[0]
        for duration in (.4,.375,.35,.325,.3,.275,.25):
            terminal=support+(xi-support)*np.exp(plan.omega*duration)
            target_x=float(np.clip(terminal[0]-float(getattr(c,'cross_forward_capture_margin',.005)),far+.05,feet[1,0]+.075))
            if not far+.05<=target_x<=feet[0,0]+.29:continue
            if not target_x-.025<=terminal[0]<=target_x+.04:continue
            candidates=[]
            for margin in (.035,.045,.055):
                targets=feet.copy();targets[0,:2]=[target_x,terminal[1]-margin]
                targets[0,2]=plan.feet0[0,2]
                separation=feet[1,1]-targets[0,1]
                if not .045<=separation<=.19:continue
                if not targets[0,1]+.025<=terminal[1]<=feet[1,1]-.025:continue
                option=copy.copy(c);option.transfer=option.swing=option.middle=0.
                option.second_swing=duration;option.capture_launch_margin=margin
                option.forward_capture_margin=float(terminal[0]-target_x)
                candidates.append((option,targets+origin))
            if len(candidates)==3:break
        else:return
        supervisor=a.e.base.SUPERVISOR
        selected=a.e.RAW_SELECT(supervisor,est,candidates[1][0],candidates,'cross',self.route_height)
        chosen,targets=candidates[selected];previous=plan.second_swing
        plan.second_swing=duration;plan.ends[3:]+=duration-previous
        plan.feet1[1]=targets[1]-origin;plan.feet2=targets-origin
        plan.launch_margin=chosen.capture_launch_margin;plan.forward_capture_margin=chosen.forward_capture_margin
        plan.x_delay=.12
        self.landing=None;self.transfer_velocity_integral[:]=0.;self.cross_capture_done=True
        path=supervisor.out/'step_decisions.jsonl';lines=path.read_text().splitlines();event=json.loads(lines[-1])
        event.update(decision_type='remaining_cross_capture',completed_phase_durations_zero=True,physical_guards_changed=False)
        lines[-1]=json.dumps(event);path.write_text('\n'.join(lines)+'\n')
        with (supervisor.out/'cross_capture_replanning.jsonl').open('a') as f:
            f.write(json.dumps(dict(clock=clock,observed_DCM=xi.tolist(),support=support.tolist(),
                predicted_terminal_DCM=terminal.tolist(),targets=targets.tolist(),second_swing_s=duration,
                chosen=selected,lateral_margin=chosen.capture_launch_margin,forward_margin=chosen.forward_capture_margin,
                strict_lift_gates_unchanged=True,no_pose_or_force_injection=True))+'\n')


    def update(self,est,state,clock,**kwargs):
        command=super().update(est,state,clock,**kwargs)
        angle=float(getattr(self.config,'cross_toe_pitch_rad',0.))
        if not 0.<=angle<=.06:raise ValueError('Toe landing pitch outside0..0.06rad')
        if self.plan is not None and int(command['phase'][0])==2 and angle:
            from scipy.spatial.transform import Rotation
            duration=self.plan.second_swing
            u=float(np.clip(((self.plan_clock-self.plan.ends[2])/duration-.5)/.4,0.,1.))
            blend=u**3*(10-15*u+6*u*u)
            command['right_foot_rot_matrix']=Rotation.from_rotvec([0.,angle*blend,0.]).as_matrix()
            command['right_foot_ang_rate']=np.array([0.,angle*30*u*u*(1-u)**2/(.4*duration),0.])
        return command


if __name__=='__main__':
    a.AdaptiveCrossTasks=CenterCaptureCrossTasks;a.FAMILY='center_captured_cross_grid_v1'
    out=Path(sys.argv[sys.argv.index('--out')+1])
    try:a.main()
    finally:
        path=out/'result.json'
        if path.exists():
            r=relocate_recorded_paths(json.loads(path.read_text()));r['strategy'].update(timing_and_foothold_from_observed_touchdown=True,
                trailing_swing_bounds_s=[.25,.4],command_profile_requires_matched_training=True)
            for source in [Path(__file__),Path(captured.__file__),Path(recovered.__file__)]:
                r['source_sha256'][str(source)]=hashlib.sha256(source.read_bytes()).hexdigest()
                (out/'source_snapshot'/source.name).write_bytes(source.read_bytes())
            path.write_text(json.dumps(r,indent=2)+'\n')
