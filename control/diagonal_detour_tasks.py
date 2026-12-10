"""A short positive-Y detour using the measured obstacle edge and native WBC.

The object is narrower than the two-foot walking corridor and off center.
This is a limited bypass primitive, not a solution for a centered 50cm beam.
No base force, pose assignment, contact truth or hardware I/O is used.
"""

from tools.project_paths import relocate as relocate_recorded_paths
import json
from pathlib import Path
import numpy as np
from native_crossing_tasks import NativeCrossingTasks,anchors_from_est
from native_dcm_landing import DCMLanding
from model_based_crossing import CaptureLanding
from native_crossing_feedback import corrected_com_velocity
from model_based_crossing import CrossingPlan


class DetourPlan(CrossingPlan):
    def sample_feet(self,t):
        phase,feet,stance=super().sample_feet(t)
        if phase==3:
            start=self.ends[2];u=(t-start)/self.second_swing
            scale=float(getattr(self,'second_foot_lift_scale',1.))
            feet[0,2]-=(1-scale)*self.height*np.sin(np.pi*np.clip(u,0,1))**2
        return phase,feet,stance


class DetourLanding(DCMLanding):
    def sample(self,t,reference,measured):
        result=list(super().sample(t,reference,measured))
        if reference[0]==3 and not getattr(self,'capture_route_clear',False):
            start=float(self.plan.ends[2]);duration=.18;elapsed=t-start
            if elapsed<=duration:
                y,dy,ddy=CaptureLanding.evaluate(self.early_lateral,elapsed,duration)
                result[4][0,1]=y;result[5][0,1]=dy;result[6][0,1]=ddy
                target=max(self.landing_y[0],self.lateral_limits[0][0]);remaining=max(.04,self.plan.ends[3]-t)
                self.segments[0]=(t,remaining,CaptureLanding.polynomial(y,dy,ddy,target,remaining))
        return tuple(result)


class DiagonalDetourTasks(NativeCrossingTasks):
    def __init__(self,config,baseplan,**kwargs):
        super().__init__(config,baseplan,**kwargs)
        self.strategy_events=[]
        self.lateral_prepared=False;self.lateral_prepare_clock=None

    def prepare(self,est,**kwargs):
        shift=float(getattr(self.config,'diagonal_preparation_y_m',0.))
        if shift and not self.lateral_prepared:
            if not 0.<shift<=.04:raise ValueError('Bounded preparation must be within4cm')
            if self.lateral_prepare_clock is None:
                self.lateral_destination=est['com_position'].copy()+[0.,shift,0.]
                self.lateral_coefficients=[CaptureLanding.polynomial(est['com_position'][k],est['com_velocity'][k],0.,self.lateral_destination[k],.8) for k in range(3)]
            return
        if not hasattr(self.config,'obstacle_y_max'):
            raise ValueError('Bypass requires an observed obstacle Y edge')
        vertices=[np.asarray(v) for v in relocate_recorded_paths(json.loads(Path(self.config.sole_geometry).read_text()))['vertices']]
        # An enclosing local box remains conservative after rotation. Use only
        # fixed geometry and the causal estimated ankle/rotation to decide when
        # the whole sole has passed the observed far edge.
        self.sole_boxes=[np.array([[x,y,z] for x in (v[:,0].min(),v[:,0].max())
            for y in (v[:,1].min(),v[:,1].max()) for z in (v[:,2].min(),v[:,2].max())]) for v in vertices]
        feet=anchors_from_est(est);right_min=float((vertices[0]@est['right_foot_rot_matrix'].T)[:,1].min())
        edge=float(self.config.obstacle_y_max)
        center=max(float(feet[:,1].mean()),edge+.02-right_min+.065,float(getattr(self.config,'diagonal_target_center_y_m',-.5)))
        if center-float(feet[:,1].mean())>.06:
            raise ValueError('Obstacle needs a separate lateral gait; diagonal primitive limited to6cm')
        targets=feet.copy();targets[:,0]=self.config.near+self.config.depth+self.config.margin
        targets[0,0]+=.015;targets[:,1]=[center-.065,center+.065]
        super().prepare(est,landing_targets_world=targets,local_origin_xy=True,obstacle_height=0.)
        scale=float(getattr(self.config,'diagonal_second_lift_scale',1.))
        if not .4<=scale<=1.:raise ValueError('Second-foot lift scale outside declared bounds')
        if scale!=1.:
            self.plan.__class__=DetourPlan;self.plan.second_foot_lift_scale=scale
        if self.landing is not None:
            # Crossing normally preserves lateral foot coordinates. A detour
            # does not: start from the actual Y toward the planned new Y,
            # rather than holding the old Y until late capture corrections.
            for active,start,end,position,target in (
                (1,self.plan.ends[0],self.plan.ends[1],self.plan.feet0[1,1],self.plan.feet1[1,1]),
                (0,self.plan.ends[2],self.plan.ends[3],self.plan.feet1[0,1],self.plan.feet2[0,1])):
                self.landing.segments[active]=(start,end-start,CaptureLanding.polynomial(position,0.,0.,target,end-start))
            if getattr(self.config,'diagonal_constrain_capture',False):
                landing=DetourLanding.__new__(DetourLanding);landing.__dict__.update(self.landing.__dict__)
                safe_y=edge+.02-right_min-self.reference_origin[1]
                landing.lateral_limits=np.array([[safe_y,.20],[safe_y,.20]])
                landing.early_lateral=CaptureLanding.polynomial(self.plan.feet1[0,1],0.,0.,safe_y,.18)
                self.landing=landing
        self.strategy_events.append(dict(kind='depth_edge_diagonal_bypass',observed_y_max=edge,
            right_sole_y_offset=right_min,nominal_foot_targets=targets.tolist(),
            swing_clearance_m=self.config.clearance,obstacle_height_m=self.config.height))

    def update(self,est,s,clock,**kwargs):
        if (self.plan is not None and isinstance(self.landing,DetourLanding)
                and getattr(self.config,'diagonal_release_after_far',False)):
            rear=float((self.sole_boxes[0]@est['right_foot_rot_matrix'].T)[:,0].min()
                +est['right_ankle_position'][0])
            clear=rear>self.config.near+self.config.depth+.01
            if clear!=getattr(self.landing,'capture_route_clear',False):
                self.strategy_events.append(dict(kind='capture_route_clearance',clock=clock,
                    whole_sole_rear_x=rear,observed_far=self.config.near+self.config.depth,clear=clear))
            self.landing.capture_route_clear=clear
            safe_y=self.config.obstacle_y_max+.02-float(
                (self.sole_boxes[0]@est['right_foot_rot_matrix'].T)[:,1].min())-self.reference_origin[1]
            self.landing.lateral_limits[0,0]=-.20 if clear else safe_y
        if self.plan is None and hasattr(self,'lateral_coefficients') and not self.lateral_prepared:
            if self.lateral_prepare_clock is None:self.lateral_prepare_clock=clock
            elapsed=clock-self.lateral_prepare_clock
            p,v,a=np.asarray([CaptureLanding.evaluate(c,elapsed,.8) for c in self.lateral_coefficients]).T
            feet=anchors_from_est(est);ref=(0,p,v,a,feet,np.zeros((2,3)),np.zeros((2,3)),[0,1])
            corrected,self.last_correction=corrected_com_velocity(ref,est['com_position'],0,est['body_rot_matrix'])
            command={k:v.copy() for k,v in self.baseplan.items()}
            command.update(mode=np.ones(1),phase=np.zeros(1),com_position=p,com_velocity=corrected)
            if elapsed>=1.1:
                self.lateral_prepared=True;self.baseplan['com_position']=est['com_position'].copy()
                self.strategy_events.append(dict(kind='lateral_com_preparation',clock=clock,target=self.lateral_destination.tolist()))
            return command
        return super().update(est,s,clock,**kwargs)
