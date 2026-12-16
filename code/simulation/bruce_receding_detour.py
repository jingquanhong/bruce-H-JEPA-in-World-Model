"""Causal per-step route replanning with fixed reachable footholds and recovery.

Analytic controller, not a learned result. No simulator truth/contact force is
read. All existing physical actuator, thermal, contact and tilt guards remain.
"""

from tools.project_paths import relocate as relocate_recorded_paths
import argparse,copy,hashlib,json,os,sys
from pathlib import Path
from types import SimpleNamespace
import numpy as np
ROOT=Path(__file__).resolve().parents[1]
sys.path[:0]=[str(ROOT/'simulation'),str(ROOT/'control')]
import native_crossing_tasks as nt
from native_crossing_tasks import NativeCrossingTasks,anchors_from_est
from native_crossing_feedback import corrected_com_velocity
from native_dcm_landing import DCMLanding
from model_based_crossing import minjerk
from observed_contact_terminal import ObservedContactTerminal
from bruce_rolling_contact_wbc import rolling_contacts


class RecedingDetour(NativeCrossingTasks):
    def __init__(self,config,baseplan,**kwargs):
        super().__init__(copy.copy(config),baseplan,**kwargs)
        self.strategy_events=[];self.stage=0;self.ready_since=None;self.done=False
        self.config.measured_plan_start=False
        self.config.strict_coincident_transfer=True;self.config.coincident_transfer_timeout_s=1.5
        self.config.coincident_integral_gain=5.;self.config.lift_wait_controller='legacy'
        self.soles=[np.asarray(v) for v in relocate_recorded_paths(json.loads(Path(config.sole_geometry).read_text()))['vertices']]

    def prepare(self,est,**kwargs):
        feet=anchors_from_est(est);center=feet[:,:2].mean(0)
        if not hasattr(self,'route_height'):
            self.route_height=float(est['com_position'][2]);self.near_x=feet[:,0].copy()
            self.route_y=float(self.config.obstacle_y_max)+max(abs(v[:,1]).max() for v in self.soles)+.065+.025
            self.route_x=self.config.near+self.config.depth+self.config.margin+.045
        right_bounds=self.soles[0]@est['right_foot_rot_matrix'].T+feet[0]
        left_bounds=self.soles[1]@est['left_foot_rot_matrix'].T+feet[1]
        clear=min(right_bounds[:,1].min(),left_bounds[:,1].min())>self.config.obstacle_y_max+.015
        targets=feet.copy()
        if not clear:
            step=min(.04,max(.015,self.route_y-center[1]));targets[:,1]=center[1]+step+[-.065,.065]
            targets[:,0]=self.near_x
        else:
            targets[:,0]=np.minimum(feet[:,0]+.07,self.route_x)
            targets[:,1]=center[1]+[-.065,.065]
            self.done=bool((targets[:,0]>=self.route_x-1e-8).all())
        self.baseplan['com_position']=est['com_position'].copy();self.baseplan['com_position'][2]=self.route_height
        self.baseplan['com_velocity']=np.zeros(3)
        super().prepare(est,landing_targets_world=targets,local_origin_xy=True,obstacle_height=0.,enable_landing=False)
        self.plan.launch_margin=float(getattr(self.config,'capture_launch_margin',.04))
        self.recovery=None
        self.strategy_events.append(dict(stage=self.stage,clock=float(est['time_stamp'][0])-.6,
            kind='forward' if clear else 'lateral',estimated_center=center.tolist(),
            footholds=targets.tolist(),observed_y_max=float(self.config.obstacle_y_max),
            route_height=self.route_height,route_x=self.route_x,route_y=self.route_y,
            whole_soles_clear_observed_side=bool(clear),footholds_fixed_during_swing=True,
            highlevel_worldmodel_used=False))

    def update(self,est,s,clock,**kwargs):
        if self.plan is not None:
            feet=anchors_from_est(est);contacts=np.asarray(est['foot_contacts']).reshape(2,2).any(1)
            target=feet[:,:2].mean(0)+[self.config.stand_forward,0.]
            settled=(self.plan_clock>=self.plan.ends[3]+1. and contacts.all()
                and np.linalg.norm(est['com_velocity'][:2])<.035 and est['body_rot_matrix'][2,2]>.995
                and np.max(abs(est['com_position'][:2]-target))<.012)
            self.ready_since=clock if settled and self.ready_since is None else self.ready_since if settled else None
            if not self.done and self.ready_since is not None and clock-self.ready_since>=.25:
                self.stage+=1;self.plan=None;self.landing=None;self.terminal=None;self.ready_since=None
                self.plan_clock=0.;self.gate_wait=0.;self.gate_passed.clear();self.gate_fault=False
                self.prepare(est)
            self.plan.causal_launch=dict(com=est['com_position']-self.reference_origin,
                velocity=est['com_velocity'].copy(),support=est['left_foot_position']-self.reference_origin,clock=clock)
        command=super().update(est,s,clock,**kwargs)
        if self.plan is not None:
            if self.terminal is not None and int(command['phase'][0])==0:
                if self.recovery is None:self.recovery=ObservedContactTerminal(self.plan.omega,self.route_height-self.reference_origin[2],self.config.stand_forward)
                c,v,a=self.recovery.sample(clock,est,self.reference_origin)
                command['com_position']=c+self.reference_origin
                command['com_velocity'],self.last_correction=corrected_com_velocity(
                    (4,c,v,a),est['com_position']-self.reference_origin,0,est['body_rot_matrix'])
            for side,start,end in [('left',self.plan.ends[0],self.plan.ends[1]),('right',self.plan.ends[2],self.plan.ends[3])]:
                duration=(end-start)*.25;u=float(np.clip((self.plan_clock-(end-duration))/duration,0,1))
                command[side+'_foot_position'][2]-=.003*minjerk(u)
                command[side+'_foot_velocity'][2]-=.003*30*u*u*(1-u)**2/duration
        return command


def main():
    p=argparse.ArgumentParser(description=__doc__);p.add_argument('--arguments',type=Path,required=True);p.add_argument('--out',type=Path,required=True);a=p.parse_args()
    import native_wbc_private as wbc, multistrategy_tasks as multi,native_sensor_estimator as sensors
    original_wbc=wbc.NativeWBCPrivate;sample=nt.continuous_sample;guard=sensors.support_ready
    config=relocate_recorded_paths(json.loads(a.arguments.read_text()));soles=[np.asarray(v) for v in relocate_recorded_paths(json.loads(Path(config['sole_geometry']).read_text()))['vertices']]
    class RollingWBC(original_wbc):
        def set_state(self,state,leg_fk=None):
            est=super().set_state(state,leg_fk=leg_fk)
            if self.clock[0]>=2.6:est=rolling_contacts(est,soles);self.mm.ESTIMATOR_STATE.set(est)
            return est
    def reference(plan,t):
        ref=sample(plan,t)
        if not hasattr(plan,'causal_launch'):return ref
        launch=plan.causal_launch
        if abs(t-plan.ends[2])<1e-6:
            expected=launch['support'][1]+(plan.feet2[0,1]+plan.launch_margin-launch['support'][1])*np.exp(-plan.omega*plan.second_swing)
            ref=list(ref);ref[2]=ref[2].copy();ref[2][1]=plan.omega*(expected-ref[1][1])
        if ref[0]==3:
            if not hasattr(plan,'second_launch'):plan.second_launch=dict(launch,t=t)
            launch=plan.second_launch;elapsed=max(0.,t-launch['t']);w=plan.omega;offset=launch['com'][1]-launch['support'][1];v=launch['velocity'][1]
            ref=list(ref);ref[1]=ref[1].copy();ref[2]=ref[2].copy();ref[3]=ref[3].copy()
            ref[1][1]=launch['support'][1]+offset*np.cosh(w*elapsed)+v/w*np.sinh(w*elapsed)
            ref[2][1]=w*offset*np.sinh(w*elapsed)+v*np.cosh(w*elapsed)
            ref[3][1]=w*w*(ref[1][1]-launch['support'][1])
        return ref
    def strict(est,expected,w,support,lifting,z):
        ready,error=guard(est,expected,w,support,lifting,z)
        return bool(ready and (not lifting or support!=1 or abs(error[1])<.001)),error
    wbc.NativeWBCPrivate=RollingWBC;multi.BypassTasks=RecedingDetour;nt.continuous_sample=reference;sensors.support_ready=strict
    import run_native_reference_sim as runner
    from run_typed_strategy_sim import install_causal_rgb_archive
    config.update(out=a.out,strategy='bypass',hjepa_checkpoint=None)
    for key in ('repo','fixture','sole_geometry','initial_native_angles','obstacle_spec','imu_replay'):
        if config.get(key) is not None:config[key]=Path(config[key])
    install_causal_rgb_archive();os.environ['BRUCE_AUDIT_DETOUR_ROUTE']='1';source=Path(__file__).read_bytes()
    try:runner.main(SimpleNamespace(**config))
    finally:
        wbc.NativeWBCPrivate=original_wbc;nt.continuous_sample=sample;sensors.support_ready=guard
        if (a.out/'result.json').exists():
            path=a.out/'result.json';r=relocate_recorded_paths(json.loads(path.read_text()));qualified=r['success'] and r.get('detour_route_audit',{}).get('horizontal_detour_verified',False)
            r['strategy'].update(type='bypass',qualified_bypass=qualified,rolling_foothold_replanning=True,learned_highlevel=False)
            if r['success'] and not qualified:r.update(success=False,outcome='detour_route_not_satisfied')
            r['source_sha256'][str(Path(__file__))]=hashlib.sha256(source).hexdigest()
            (a.out/'source_snapshot'/Path(__file__).name).write_bytes(source);path.write_text(json.dumps(r,indent=2)+'\n')


if __name__=='__main__':main()
