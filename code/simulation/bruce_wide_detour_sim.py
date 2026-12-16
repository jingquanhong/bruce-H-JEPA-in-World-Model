"""Experimental repeated local foothold planning for a wide horizontal detour.

Uses only encoder/IMU/contact estimates and causal depth envelope. Preserves
motor, tilt and support guards; no root force/pose support. Development only.
"""

from tools.project_paths import relocate as relocate_recorded_paths
import argparse,copy,hashlib,json,os,sys
from pathlib import Path
from types import SimpleNamespace
import numpy as np
ROOT=Path(__file__).resolve().parents[1]
sys.path.insert(0,str(ROOT/'control'))
from native_crossing_tasks import NativeCrossingTasks,anchors_from_est
from model_based_crossing import CaptureLanding
from native_dcm_landing import DCMLanding
from support_relative_preview import forward_support_reference


class RepeatedDetour(NativeCrossingTasks):
    def __init__(self,config,baseplan,**kwargs):
        super().__init__(copy.copy(config),baseplan,**kwargs)
        self.strategy_events=[];self.stage=0;self.ready_since=None;self.complete=False
        self.config.measured_plan_start=True;self.config.terminal_vertical_mode='planned_hold'

    def prepare(self,est,**kwargs):
        feet=anchors_from_est(est);center=feet[:,:2].mean(0)
        if not hasattr(self,'route_y'):
            vertices=[np.asarray(v) for v in relocate_recorded_paths(json.loads(Path(self.config.sole_geometry).read_text()))['vertices']]
            halfwidth=max(abs(v[:,1]).max() for v in vertices)
            # A measured depth envelope plus fixed foot mesh defines a route.
            self.route_y=float(self.config.obstacle_y_max)+halfwidth+.065+.025
            self.initial_x=float(center[0]);self.route_x=self.config.near+self.config.depth+self.config.margin+.045
        targets=feet.copy();remaining=self.route_y-center[1]
        lateral=remaining>.012
        if lateral:
            step=min(float(getattr(self.config,'detour_step_y',.04)),remaining)
            if not 0<step<=.06:raise ValueError('Detour lateral step exceeds6cm')
            targets[:,1]=center[1]+step+[-.065,.065]
            # Both soles stay on the near side until the full stance clears.
            targets[:,0]=feet[:,0]
        else:
            step=min(float(getattr(self.config,'detour_step_x',.07)),max(0,self.route_x-center[0]))
            targets[:,0]=feet[:,0]+step
            targets[:,1]=center[1]+[-.065,.065]
            self.complete=step<.005
        self.config.adaptive_x=not lateral
        super().prepare(est,landing_targets_world=targets,local_origin_xy=True,obstacle_height=0.)
        if self.landing is not None:
            if lateral and getattr(self.config,'detour_preserve_lead_foot',True):
                from multistrategy_tasks import SecondFootCapture
                landing=SecondFootCapture.__new__(SecondFootCapture)
                landing.__dict__.update(self.landing.__dict__);self.landing=landing
            for active,start,end,position,target in (
                (1,self.plan.ends[0],self.plan.ends[1],self.plan.feet0[1,1],self.plan.feet1[1,1]),
                (0,self.plan.ends[2],self.plan.ends[3],self.plan.feet1[0,1],self.plan.feet2[0,1])):
                self.landing.segments[active]=(start,end-start,CaptureLanding.polynomial(position,0.,0.,target,end-start))
        self.strategy_events.append(dict(stage=self.stage,kind='lateral' if lateral else 'forward',
            observed_y_max=float(self.config.obstacle_y_max),observed_near=float(self.config.near),
            route_y=self.route_y,route_x=self.route_x,estimated_center=center.tolist(),footholds=targets.tolist()))

    def update(self,est,s,clock,**kwargs):
        if self.plan is not None and self.config.planner=='quasistatic':
            if not hasattr(self,'soles'):
                self.soles=[np.asarray(v) for v in relocate_recorded_paths(json.loads(Path(self.config.sole_geometry).read_text()))['vertices']]
            points=[]
            for side,vertices in zip(('right','left'),self.soles):
                world=vertices@est[side+'_foot_rot_matrix'].T+est[side+'_ankle_position']
                points.append(world[world[:,2]<=world[:,2].min()+.0005].mean(0))
            for i in range(2):self.plan.targets[i][1]=points[i][1]-self.reference_origin[1]
            self.plan.targets[2][1]=np.mean(points,axis=0)[1]-self.reference_origin[1]
        if self.plan is not None and not self.complete:
            contacts=np.asarray(est['foot_contacts']).reshape(2,2).any(1)
            settled=(self.plan_clock>=self.plan.ends[3]+1. and contacts.all()
                and np.linalg.norm(est['com_velocity'][:2])<.045 and est['body_rot_matrix'][2,2]>.995)
            self.ready_since=clock if settled and self.ready_since is None else self.ready_since if settled else None
            if self.ready_since is not None and clock-self.ready_since>=.3:
                self.stage+=1;self.plan=None;self.landing=None;self.terminal=None;self.ready_since=None
                self.plan_clock=0.;self.gate_wait=0.;self.gate_passed.clear();self.gate_fault=False
                self.prepare(est)
        return super().update(est,s,clock,**kwargs)


def main():
    p=argparse.ArgumentParser(description=__doc__);p.add_argument('--arguments',type=Path,required=True);p.add_argument('--out',type=Path,required=True);a=p.parse_args()
    import multistrategy_tasks
    import run_native_reference_sim as runner
    from run_typed_strategy_sim import install_causal_rgb_archive
    multistrategy_tasks.BypassTasks=RepeatedDetour
    original=DCMLanding.sample
    def sample(self,t,reference,measured):
        return forward_support_reference(original(self,t,reference,measured),measured,self.plan.feet1[1])[0]
    DCMLanding.sample=sample
    values=relocate_recorded_paths(json.loads(a.arguments.read_text()));values.update(out=a.out,strategy='bypass',hjepa_checkpoint=None)
    for key in ('repo','fixture','sole_geometry','initial_native_angles','obstacle_spec','imu_replay'):
        if values.get(key) is not None:values[key]=Path(values[key])
    install_causal_rgb_archive();os.environ['BRUCE_AUDIT_DETOUR_ROUTE']='1'
    source=Path(__file__).read_bytes()
    try:runner.main(SimpleNamespace(**values))
    finally:
        DCMLanding.sample=original
        if (a.out/'result.json').exists():
            path=a.out/'result.json';r=relocate_recorded_paths(json.loads(path.read_text()))
            qualified=r['success'] and r.get('detour_route_audit',{}).get('horizontal_detour_verified',False)
            r['strategy'].update(type='bypass',qualified_bypass=qualified,rolling_foothold_replanning=True)
            if r['success'] and not qualified:r.update(success=False,outcome='detour_route_not_satisfied')
            r['source_sha256'][str(Path(__file__))]=hashlib.sha256(source).hexdigest()
            (a.out/'source_snapshot'/Path(__file__).name).write_bytes(source)
            path.write_text(json.dumps(r,indent=2)+'\n')


if __name__=='__main__':main()
