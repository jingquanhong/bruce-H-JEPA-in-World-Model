"""Observable two-stage bypass using the same unconstrained floating-base WBC.

The robot first steps laterally on the near side, settles, and then progresses
past the obstacle outside its lateral envelope. No root pose/force is written.
Strategy parameters are high-level footholds and COM references, not a policy
trained with PPO. A wide obstacle is explicitly rejected as unreachable here.
"""

from tools.project_paths import relocate as relocate_recorded_paths
import copy
import numpy as np
from native_crossing_tasks import NativeCrossingTasks,anchors_from_est
from native_dcm_landing import DCMLanding


class SecondFootCapture(DCMLanding):
    def sample(self,t,reference,measured):
        # Preserve the first planned lateral foothold. Capture residual DCM
        # error with the second foot, whose landing completes double support.
        if reference[0]<3:return reference
        return super().sample(t,reference,measured)



class BypassTasks(NativeCrossingTasks):
    def __init__(self,config,baseplan,**kwargs):
        super().__init__(copy.copy(config),baseplan,**kwargs)
        self.config.measured_plan_start=True
        self.strategy_stage=0;self.strategy_events=[];self.stage_ready_since=None
        self.bypass_origin_y=None
        self.lateral_cycles=int(getattr(config,'bypass_lateral_cycles',2))
        if not 2<=self.lateral_cycles<=6:raise ValueError('Lateral cycles outside bounded experiment range')
        self.forward_done=False
        import json
        from pathlib import Path
        self.sole_vertices=[np.asarray(v) for v in relocate_recorded_paths(json.loads(Path(config.sole_geometry).read_text()))['vertices']]

    def prepare(self,est,**kwargs):
        if self.strategy_stage<self.lateral_cycles:
            shift=float(self.config.bypass_lateral_m)
            if not .10<=abs(shift)<=.16:raise ValueError('Bypass lateral displacement outside declared search bounds')
            # Width must come from perception for sensor-only evaluations.
            width=float(self.config.obstacle_width)
            feet=anchors_from_est(est);targets=feet.copy()
            if self.bypass_origin_y is None:self.bypass_origin_y=float(feet[:,1].mean())
            # Retain a 13cm final stance instead of carrying the wider
            # measured initial stance into the edge of the workspace.
            targets[:,1]=self.bypass_origin_y+shift*(self.strategy_stage+1)/self.lateral_cycles+np.array([-.065,.065])
            short_advance=getattr(self.config,'bypass_lateral_step_forward_m',None)
            if short_advance is not None:
                if not 0.<=short_advance<=.04:raise ValueError('Lateral-cycle advance outside declared bounds')
                targets[:,0]+=short_advance
            elif self.strategy_stage==0:
                # A diagonal lead step retains the standing forward COM
                # offset. The trailing foot remains behind the near face.
                targets[1,0]+=max(0.,self.config.near-.04)
            else:
                # With the final footholds outside the lateral envelope,
                # progress diagonally rather than stopping forward momentum.
                targets[:,0]=np.maximum(targets[:,0],self.config.near+.02)
            if self.strategy_stage==self.lateral_cycles-1 and np.min(abs(targets[:,1]))<=width/2+.012:raise ValueError('Bypass footholds do not clear observed lateral envelope')
            if abs(targets[:,1]).max()>.235:raise ValueError('Bypass footholds outside physical workspace')
            super().prepare(est,landing_targets_world=targets,local_origin_xy=True,obstacle_height=0.,
                enable_landing=not getattr(self.config,'bypass_fixed_lateral_footholds',False))
            if self.landing is not None and getattr(self.config,'bypass_second_capture',False):
                second=SecondFootCapture.__new__(SecondFootCapture)
                second.__dict__.update(self.landing.__dict__)
                self.landing=second
            if self.landing is not None and hasattr(self.landing,'adaptive_x'):
                # Capture lateral model error at touchdown while keeping both
                # near-side feet behind the obstacle during the detour.
                self.landing.adaptive_x=False
                from model_based_crossing import CaptureLanding
                # The native crossing's nominal lateral targets coincide
                # with its starting feet. A detour does not: initialize its
                # C2 swing toward the actual planned foothold, rather than
                # holding the starting Y and chasing it late in the swing.
                for active,start,end,position,target in (
                    (1,self.plan.ends[0],self.plan.ends[1],self.plan.feet0[1,1],self.plan.feet1[1,1]),
                    (0,self.plan.ends[2],self.plan.ends[3],self.plan.feet1[0,1],self.plan.feet2[0,1])):
                    if active==0 and getattr(self.landing,'early_second_capture',False):continue
                    self.landing.segments[active]=(start,end-start,CaptureLanding.polynomial(position,0.,0.,target,end-start))
        else:
            increment=getattr(self.config,'bypass_forward_step_m',None)
            if increment is None:
                super().prepare(est,local_origin_xy=True,obstacle_height=0.)
                self.forward_done=True
            else:
                if not .04<=increment<=.12:raise ValueError('Forward cycle outside declared bounds')
                feet=anchors_from_est(est);targets=feet.copy()
                goal=self.config.near+self.config.depth+self.config.margin+.015
                targets[:,0]=np.minimum(feet[:,0]+increment,goal)
                self.forward_done=bool((targets[:,0]>=goal-1e-8).all())
                super().prepare(est,landing_targets_world=targets,local_origin_xy=True,obstacle_height=0.)
        self.strategy_events.append(dict(stage=self.strategy_stage,kind='lateral' if self.strategy_stage<self.lateral_cycles else 'forward',
            footholds_world=(self.plan.feet2+self.reference_origin).tolist()))

    def update(self,est,s,clock,**kwargs):
        if self.plan is not None and self.config.planner=='quasistatic':
            # BRUCE has no ankle roll joint. A shifted stance can contact at
            # a sole edge, so its ankle center is not its current support line.
            # Derive that line from encoders, IMU and the known sole mesh only.
            points=[]
            for side,vertices in zip(('right','left'),self.sole_vertices):
                world=vertices@est[side+'_foot_rot_matrix'].T+est[side+'_ankle_position']
                points.append(world[world[:,2]<=world[:,2].min()+.0005].mean(0))
            # Only the lateral support line follows a rolling sole. Chasing
            # the toe/heel selected by tiny pitch errors moves the X target
            # by several cm and creates positive feedback during transfer.
            # Plan targets are local; encoder-derived points are world-frame.
            self.plan.targets[0][0]=self.plan.feet0[0,0]+.015
            self.plan.targets[1][0]=self.plan.feet1[1,0]+.015
            self.plan.targets[2][0]=self.plan.feet2[:,0].mean()+.015
            self.plan.targets[0][1]=points[0][1]-self.reference_origin[1]
            self.plan.targets[1][1]=points[1][1]-self.reference_origin[1]
            self.plan.targets[2][1]=np.mean(points,axis=0)[1]-self.reference_origin[1]
        if (self.plan is not None and self.config.planner=='quasistatic'
                and getattr(self.config,'measured_middle_handoff',False)
                and 1 in self.gate_passed and 2 not in self.gate_passed
                and getattr(self.plan,'middle_coefficients',None) is None):
            # At touchdown, carry the measured COM velocity into the next
            # double-support transfer. Restarting at the old support target
            # with zero speed commands a reversal precisely at landing.
            from model_based_crossing import CaptureLanding
            duration=self.plan.ends[2]-self.plan.ends[1]
            p=est['com_position']-self.reference_origin;v=est['com_velocity']
            self.plan.middle_coefficients=[CaptureLanding.polynomial(p[k],v[k],0.,self.plan.targets[1][k],duration) for k in range(3)]
        if self.plan is not None and (self.strategy_stage<self.lateral_cycles or not self.forward_done):
            contacts=np.asarray(est['foot_contacts']).reshape(2,2).any(1)
            settled=(self.plan_clock>=self.plan.ends[3]+.8 and contacts.all()
                and np.linalg.norm(est['com_velocity'][:2])<.06 and est['body_rot_matrix'][2,2]>.99)
            self.stage_ready_since=clock if settled and self.stage_ready_since is None else self.stage_ready_since if settled else None
            if self.stage_ready_since is not None and clock-self.stage_ready_since>=.2:
                self.strategy_stage+=1;self.plan=None;self.landing=None;self.terminal=None;self.stage_ready_since=None
                self.plan_clock=0.;self.gate_wait=0.;self.gate_passed.clear();self.gate_fault=False
                self.baseplan['com_position']=est['com_position'].copy();self.baseplan['com_velocity']=np.zeros(3)
                self.prepare(est)
        command=super().update(est,s,clock,**kwargs)
        depth=float(getattr(self.config,'touchdown_depth_m',0.))
        if not 0.<=depth<=.006:raise ValueError('Touchdown depth outside bounded motor-task search')
        if self.plan is not None and depth:
            from model_based_crossing import minjerk
            t=self.plan_clock
            for k,start,end in [(1,self.plan.ends[0],self.plan.ends[1]),(0,self.plan.ends[2],self.plan.ends[3])]:
                duration=(end-start)*.3;u=float(np.clip((t-(end-duration))/duration,0.,1.))
                side=('right','left')[k]
                command[side+'_foot_position'][2]-=depth*minjerk(u)
                command[side+'_foot_velocity'][2]-=depth*30*u*u*(1-u)**2/duration
        return command
