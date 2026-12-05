"""Serializable DCM sidestep/forward tasks; native WBC is the only actuator.

Nominal DCM offsets follow BRUCE high_level.get_DCM_nom. The explicit hybrid
state makes measured-contact handoffs and hypothetical feedback clonable. No
physics engine, shared robot memory, serial connection or base writer is used.
"""
import numpy as np
from types import SimpleNamespace
from native_crossing_tasks import NativeCrossingTasks,anchors_from_est
from native_crossing_feedback import corrected_com_velocity,TerminalBalanceReference
from native_lift_wait import lift_wait_velocity
from model_based_crossing import CaptureLanding,minjerk


class PureDCMDetourTasks(NativeCrossingTasks):
    def __init__(self,config,baseplan,**kwargs):
        super().__init__(config,baseplan,**kwargs)
        self.period=float(getattr(config,'native_gait_period_s',.4));self.width=.13
        self.lift=float(getattr(config,'native_foot_lift_m',.02));self.forward_bias=.025
        if not .3<=self.period<=.6 or not .01<=self.lift<=.04:raise ValueError('DCM gait outside declared experiment bounds')
        self.stage=0;self.strategy_events=[];self.walk_state='prepare';self.start_clock=None;self.stance=0
        self.steps=0;self.state_clock=0.;self.next_replan=0.;self.transfer_integral=np.zeros(2)
        self.settled_since=None;self.target_y=float(config.bypass_lateral_m)
        self.start_x=None;self.forward_y=None;self.terminal=None
        self.cycle_clock=None;self.cycle_com=None;self.velocity_integral=np.zeros(2);self.velocity_command_bias=np.zeros(2)

    def raw_velocity_goal(self,est):
        c=est['com_position'];v=np.zeros(2)
        if self.stage==0:
            v[0]=np.clip(.6*(self.start_x-c[0]),-.03,.03)
            v[1]=np.clip(.8*(self.target_y-c[1]),.015,.06)
        elif self.stage==1:
            v[0]=float(getattr(self.config,'native_forward_speed',.07))
            v[1]=np.clip(.8*(self.forward_y-c[1]),-.025,.025)
        return v

    def velocity_goal(self,est):
        return np.clip(self.raw_velocity_goal(est)+self.velocity_command_bias,[-.08,-.16],[.12,.16])

    def points(self,est):
        import json
        from pathlib import Path
        if not hasattr(self,'sole_vertices'):
            self.sole_vertices=[np.asarray(v) for v in json.loads(Path(self.config.sole_geometry).read_text())['vertices']]
        return [v@est[s+'_foot_rot_matrix'].T+est[s+'_ankle_position'] for v,s in zip(self.sole_vertices,('right','left'))]

    def request_stop(self,est):
        points=self.points(est)
        if self.stage==0:
            edge=float(getattr(self.config,'obstacle_y_max',self.config.obstacle_width/2))
            return min(p[:,1].min() for p in points)>edge+.012 and est['com_position'][1]>=self.target_y-.02
        if self.stage==1:return min(p[:,0].min() for p in points)>self.config.near+self.config.depth+.03
        return True

    def begin_forward_preview(self,est,clock):
        import copy
        config=copy.copy(self.config)
        config.pre_balance_forward_shift_m=0.;config.pre_balance_height_change_m=0.
        config.measured_support_launch=False;config.measured_plan_start=True
        config.transfer=1.;config.swing=.5;config.second_swing=None;config.middle=0.
        config.clearance=.02
        self.forward_tasks=NativeCrossingTasks(config,self.baseplan)
        targets=anchors_from_est(est)
        targets[:,0]+=.15
        self.forward_tasks.prepare(est,landing_targets_world=targets,local_origin_xy=True,obstacle_height=0.)
        self.walk_state='native_forward';self.state_clock=clock;self.forward_stable_since=None
        self.strategy_events.append(dict(stage=1,kind='finite_forward_preview',clock=clock,
            local_ankle_targets=targets.tolist(),clearance_m=config.clearance))

    def forward_update(self,est,s,clock,dt):
        command=self.forward_tasks.update(est,s,clock,active=True,dt=dt)
        self.gate_fault=self.forward_tasks.gate_fault
        self.last_correction=self.forward_tasks.last_correction
        self.gates=self.forward_tasks.gates
        contacts=np.asarray(est['foot_contacts']).reshape(2,2).any(1)
        elapsed=self.forward_tasks.plan_clock-float(self.forward_tasks.plan.ends[3])
        stable=contacts.all() and np.linalg.norm(est['com_velocity'][:2])<.06 and est['body_rot_matrix'][2,2]>.99
        self.forward_stable_since=clock if stable and self.forward_stable_since is None else self.forward_stable_since if stable else None
        if elapsed>1. and self.forward_stable_since is not None and clock-self.forward_stable_since>.3:
            if self.request_stop(est):
                if self.stage!=2:self.strategy_events.append(dict(stage=2,kind='finished',clock=clock))
                self.stage=2
            elif elapsed>1.5:self.begin_forward_preview(est,clock)
        return command

    def nominal(self,est,period=None):
        feet=anchors_from_est(est);side_name=('right','left')[self.stance]
        support=est[side_name+'_foot_position'][:2]+[self.forward_bias,0.]
        T=self.period if period is None else float(period)
        velocity=self.velocity_goal(est);e=np.exp(self.omega*T);active=1-self.stance
        side=1. if active==1 else -1.
        next_ankle=feet[self.stance,:2]+velocity*T+[0.,side*self.width]
        offset=velocity*T/(e-1)+[0.,-side*self.width/(e+1)]
        active_name=('right','left')[active]
        next_offset=est[active_name+'_foot_position'][:2]-feet[active,:2]+[self.forward_bias,0.]
        expected=support+(next_ankle+next_offset+offset-support)/e
        return support,offset,expected

    def prepare(self,est,**kwargs):
        if self.plan is not None:raise RuntimeError('Detour already prepared')
        if not self.hold_ready:raise RuntimeError('Complete initial standing preparation')
        self.initialize_hold(est);self.start_x=float(est['com_position'][0]);self.height=float(est['com_position'][2])
        self.omega=np.sqrt(9.81/self.height);feet=anchors_from_est(est)
        self.floor_z=feet[:,2].copy();self.stance_anchors=feet.copy()
        self.plan=SimpleNamespace(ends=np.array([1.,1.+self.period,1.+self.period,1.+2*self.period,3.+2*self.period]),
            com0=est['com_position'].copy(),velocity0=est['com_velocity'].copy(),height=self.lift,cop_outward_bias=0.)
        self.reference_origin=np.zeros(3);self.plan_clock=0.;self.walk_state='prepare'
        _,_,target=self.nominal(est);destination=np.r_[target,self.height]
        self.prepare_coefficients=[CaptureLanding.polynomial(est['com_position'][k],est['com_velocity'][k],0.,destination[k],1.) for k in range(3)]
        self.strategy_events.append(dict(stage=0,kind='serializable_dcm_lateral',target_y=self.target_y))

    def begin_swing(self,est,clock,period=None):
        self.walk_state='swing';self.state_clock=clock;self.active=1-self.stance
        self.step_period=self.period if period is None else float(period)
        if self.cycle_clock is None:self.cycle_clock=clock;self.cycle_com=est['com_position'][:2].copy()
        self.feet_start=anchors_from_est(est);self.stance_anchors=self.feet_start.copy()
        self.feet_velocity_start=np.array([est[k+'_ankle_velocity'] for k in ('right','left')])
        self.c0=est['com_position'].copy();self.v0=est['com_velocity'].copy()
        self.cop,self.offset,_=self.nominal(est,self.step_period)
        self.foot_target=self.feet_start[self.active,:2].copy();self.next_replan=-1e6
        self.segments=None;self.transfer_integral[:]=0.
        self.strategy_events.append(dict(stage=self.stage,kind='swing',active=self.active,clock=clock,step=self.steps,period_s=self.step_period))

    def swing_reference(self,est,clock):
        elapsed=clock-self.state_clock;u=float(np.clip(elapsed/self.step_period,0.,1.));tau=min(elapsed,self.step_period)
        c=self.c0.copy();v=np.zeros(3);a=np.zeros(3);w=self.omega
        c[:2]=self.cop+(self.c0[:2]-self.cop)*np.cosh(w*tau)+self.v0[:2]*np.sinh(w*tau)/w
        v[:2]=(self.c0[:2]-self.cop)*w*np.sinh(w*tau)+self.v0[:2]*np.cosh(w*tau)
        a[:2]=w*w*(c[:2]-self.cop);c[2]=self.height
        feet=self.stance_anchors.copy();fv=np.zeros((2,3));active=self.active;duration=self.step_period
        current_xy=self.feet_start[active,:2].copy();current_v=self.feet_velocity_start[active,:2].copy();current_a=np.zeros(2)
        if self.segments is not None:
            start,T,coef=self.segments
            samples=np.asarray([CaptureLanding.evaluate(p,clock-start,T) for p in coef]).T
            current_xy,current_v,current_a=samples
        if self.segments is None or (u<.7 and clock>=self.next_replan):
            xi=est['com_position'][:2]+est['com_velocity'][:2]/w
            support,offset,_=self.nominal(est,self.step_period)
            active_name=('right','left')[active]
            foot_offset=est[active_name+'_foot_position'][:2]-est[active_name+'_ankle_position'][:2]+[self.forward_bias,0.]
            target=support+(xi-support)*np.exp(w*max(duration-elapsed,0.))-offset-foot_offset
            stance=self.stance_anchors[self.stance,:2]
            target[0]=np.clip(target[0],stance[0]-.12,stance[0]+.12)
            if self.stage==0:target[0]=min(target[0],self.config.near-.065)
            low,high=(stance[1]+.07,stance[1]+.19) if active==1 else (stance[1]-.19,stance[1]-.07)
            target[1]=np.clip(target[1],low,high)
            if self.segments is not None:target=np.clip(target,self.foot_target-.01,self.foot_target+.01)
            self.foot_target=target
            remaining=max(duration-elapsed,.04)
            coefficients=[CaptureLanding.polynomial(current_xy[k],current_v[k],current_a[k],target[k],remaining) for k in range(2)]
            self.segments=(clock,remaining,coefficients);self.next_replan=clock+.02
        feet[active,:2]=current_xy;fv[active,:2]=current_v
        start_z=self.feet_start[active,2];end_z=self.floor_z[active]-.002
        feet[active,2]=start_z+(end_z-start_z)*minjerk(u)+self.lift*np.sin(np.pi*u)**2
        fv[active,2]=(end_z-start_z)*30*u*u*(1-u)**2/duration+self.lift*np.pi/duration*np.sin(2*np.pi*u)
        if elapsed>duration:
            feet[active,2]-=min(.008,.04*(elapsed-duration));fv[active,2]=-.04
        return (1 if active==1 else 3,c,v,a,feet,fv,np.zeros((2,3)),[self.stance])

    def update(self,est,s,clock,active=False,dt=.002,**kwargs):
        if self.plan is None:return super().update(est,s,clock,active=False,dt=dt,**kwargs)
        if self.start_clock is None:self.start_clock=clock;self.state_clock=clock
        self.plan_clock=clock-self.start_clock;contacts=np.asarray(est['foot_contacts']).reshape(2,2).any(1)
        if self.walk_state=='native_forward':return self.forward_update(est,s,clock,dt)
        feet=anchors_from_est(est);velocity=np.zeros(3);acceleration=np.zeros(3);phase=0
        command={k:v.copy() for k,v in self.baseplan.items()};handoff_law=self.walk_state=='handoff'
        if self.walk_state=='prepare':
            p,velocity,acceleration=np.asarray([CaptureLanding.evaluate(a,self.plan_clock,1.) for a in self.prepare_coefficients]).T
            ref=(0,p,velocity,acceleration,feet,np.zeros((2,3)),np.zeros((2,3)),[0,1])
            if self.plan_clock>=1.:
                _,_,target=self.nominal(est);xi=est['com_position'][:2]+est['com_velocity'][:2]/self.omega;error=xi-target
                ready=bool(contacts.all() and abs(error[1])<.004 and abs(error[0])<.025)
                self.gates.append([clock,0,float(ready),*error,max(0.,self.plan_clock-1.)])
                if ready:self.begin_swing(est,clock)
                elif self.plan_clock>2.:self.gate_fault=True
        elif self.walk_state=='handoff':
            if self.request_stop(est):
                self.walk_state='settle';self.state_clock=clock;self.terminal=TerminalBalanceReference(self.omega,duration=.8,forward_bias=.025)
                self.settle_feet=feet.copy();self.settled_since=None
            _,_,target=self.nominal(est)
            p,velocity,detail=lift_wait_velocity(est['com_position'],est['com_velocity'],target,feet,self.omega,rate=6.)
            p[2]=self.height;velocity[2]=0.
            xi=est['com_position'][:2]+est['com_velocity'][:2]/self.omega;error=xi-target
            self.transfer_integral=np.clip(self.transfer_integral-4.*dt*error,-.06,.06);velocity[:2]+=self.transfer_integral
            hold_feet=self.handoff_feet.copy();hold_velocity=np.zeros((2,3))
            if not contacts.all() and contacts.any():
                from native_crossing_feedback import acceleration_com_velocity
                missing=int(np.flatnonzero(~contacts)[0]);phase=2 if missing==0 else 1
                hold_feet[missing,2]=min(self.floor_z[missing]-.002,feet[missing,2]-.003)
                hold_velocity[missing,2]=-.06
                a=np.r_[detail['acceleration'],0.];base_velocity=est['com_velocity'].copy();base_velocity[2]=0.
                velocity,_=acceleration_com_velocity((0,p,base_velocity,a),est['com_position'],est['com_velocity'],
                    phase,est['body_rot_matrix'],kp=0.,kd=0.)
                velocity[:2]+=self.transfer_integral
            ref=(0,p,velocity,np.zeros(3),hold_feet,hold_velocity,np.zeros((2,3)),[0,1])
            moving=1-self.stance;name=('right','left')[moving]
            moving_offset=est[name+'_foot_position'][:2]-est[name+'_ankle_position'][:2]+[self.forward_bias,0.]
            choices=[]
            for duration in np.linspace(.30,.50,9):
                support,offset,_=self.nominal(est,duration)
                next_ankle=support+(xi-support)*np.exp(self.omega*duration)-offset-moving_offset
                separation=(next_ankle[1]-feet[self.stance,1])*(1. if moving==1 else -1.)
                feasible=.07<=separation<=.19 and abs(next_ankle[0]-feet[self.stance,0])<=.12
                if feasible:
                    score=((separation-self.width)/.05)**2+.1*((duration-self.period)/.1)**2
                    choices.append((score,float(duration)))
            # Choose capture timing only inside the declared stepping bounds;
            # actual motor/torque/contact/tilt limits remain in the simulator.
            ready=bool(contacts[self.stance] and choices)
            chosen_period=min(choices)[1] if choices else self.period
            self.gates.append([clock,2,float(ready),*error,clock-self.state_clock])
            if self.walk_state=='handoff':
                if ready:self.begin_swing(est,clock,chosen_period)
                elif clock-self.state_clock>1.5:self.gate_fault=True
        elif self.walk_state=='swing':
            ref=self.swing_reference(est,clock);phase=1 if self.active==1 else 2
            elapsed=clock-self.state_clock
            if elapsed>=.95*self.step_period and contacts[self.active]:
                self.stance=self.active;self.walk_state='handoff';self.state_clock=clock;self.steps+=1
                self.handoff_feet=feet.copy()
                if self.steps%2==0:
                    cycle_duration=clock-self.cycle_clock
                    average=(est['com_position'][:2]-self.cycle_com)/cycle_duration
                    error=self.raw_velocity_goal(est)-average
                    self.velocity_integral=np.clip(self.velocity_integral+.5*cycle_duration*error,[-.05,-.10],[.05,.10])
                    self.velocity_command_bias=np.clip(.5*error+self.velocity_integral,[-.05,-.10],[.05,.10])
                    self.strategy_events.append(dict(stage=self.stage,kind='cycle_velocity_feedback',clock=clock,
                        measured_average_m_s=average.tolist(),velocity_bias_m_s=self.velocity_command_bias.tolist()))
                    self.cycle_clock=clock;self.cycle_com=est['com_position'][:2].copy()
            elif elapsed>self.step_period+.25:self.gate_fault=True
        elif self.walk_state=='settle':
            p,velocity,acceleration=self.terminal.sample(clock,est['com_position'],est['com_velocity'],feet)
            ref=(0,p,velocity,acceleration,self.settle_feet.copy(),np.zeros((2,3)),np.zeros((2,3)),[0,1])
            stable=contacts.all() and np.linalg.norm(est['com_velocity'][:2])<.06 and est['body_rot_matrix'][2,2]>.99
            self.settled_since=clock if stable and self.settled_since is None else self.settled_since if stable else None
            if self.stage<2 and self.settled_since is not None and clock-self.settled_since>.3:
                self.stage+=1;self.forward_y=float(est['com_position'][1]);self.walk_state='handoff';self.state_clock=clock;self.transfer_integral[:]=0.
                self.velocity_integral[:]=0.;self.velocity_command_bias[:]=0.;self.cycle_clock=clock;self.cycle_com=est['com_position'][:2].copy();self.handoff_feet=feet.copy()
                self.strategy_events.append(dict(stage=self.stage,kind='forward' if self.stage==1 else 'finished',clock=clock))
                if self.stage==1 and getattr(self.config,'bypass_native_forward',False):
                    self.begin_forward_preview(est,clock)
            if not contacts.all() and contacts.any():
                missing=int(np.flatnonzero(~contacts)[0]);phase=2 if missing==0 else 1
                ref[4][missing,2]=min(ref[4][missing,2],feet[missing,2]-.003);ref[5][missing,2]=-.06
        else:raise RuntimeError('Unknown DCM hybrid state')
        # The handoff law already expresses acceleration in native velocity
        # coordinates; other phases use the shared preview compensation.
        if not handoff_law:
            velocity,self.last_correction=corrected_com_velocity(ref,est['com_position'],phase,est['body_rot_matrix'])
        else:velocity=ref[2]
        command.update(mode=np.ones(1),phase=np.array([phase]),com_position=ref[1].copy(),com_velocity=np.asarray(velocity).copy())
        for k,side in enumerate(('right','left')):
            command[side+'_foot_position']=ref[4][k].copy();command[side+'_foot_velocity']=ref[5][k].copy()
            command[side+'_foot_rot_matrix']=np.eye(3);command[side+'_foot_ang_rate']=np.zeros(3)
        return command
