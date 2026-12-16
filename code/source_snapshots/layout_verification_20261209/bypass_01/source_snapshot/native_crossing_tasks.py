"""Shared observable crossing tasks for simulation and BRUCE native execution.

Only estimator fields and observable contacts enter this controller. No physics
engine, robot memory, actuator writer or state oracle is imported. Construct the
preview before activating a step; one instance owns pre-step and landing hold.
"""
import numpy as np
from model_based_crossing import CrossingPlan,CaptureLanding
from native_crossing_feedback import corrected_com_velocity,acceleration_com_velocity,QuasistaticCrossingPlan,TerminalBalanceReference,DCMStandingReference
from native_dcm_landing import DCMLanding


def continuous_sample(plan,t):
    ref=plan.sample(t)
    if not hasattr(plan,'solution'):return ref
    u=np.clip(t/plan.dt,0,plan.N);i=min(int(u),plan.N-1);s=u-i
    for k in range(2):
        x=plan.solution[k]
        ref[1][k]=(1-s)*x[i]+s*x[i+1]
        ref[2][k]=(1-s)*x[plan.N+1+i]+s*x[plan.N+2+i]
    return ref


def anchors_from_est(est):
    return np.array([est[k+'_ankle_position'] for k in ('right','left')])


def contact_safe_sample_time(plan,current,requested,passed):
    for boundary,end in enumerate(plan.ends[:4]):
        if boundary not in passed and current<=end+1e-10 and requested>=end:
            return float(end-1e-8)
    return requested


class NativeCrossingTasks:
    def __init__(self,config,baseplan,clamp_contact_prediction=True):
        if config.gate_source!='observable':raise ValueError('Shared tasks require observable contact/DCM gates')
        self.config=config;self.clamp_contact_prediction=clamp_contact_prediction
        self.baseplan={k:np.asarray(v,dtype=float).copy() for k,v in baseplan.items()}
        self.baseplan.update(body_rot_matrix=np.eye(3),phase=np.zeros(1),mode=np.zeros(1))
        self.plan=None;self.landing=None;self.terminal=None;self.warm=True
        self.reference_origin=None;self.plan_clock=0.;self.gate_wait=0.;self.gate_passed=set()
        self.gate_fault=False;self.gates=[];self.last_correction=np.zeros(3)
        self.hold_origin=None;self.hold_clock=None;self.last_lift_wait=None
        self.hold_shift=float(getattr(config,'pre_balance_forward_shift_m',0.))
        self.hold_height=float(getattr(config,'pre_balance_height_change_m',0.))
        if not 0<=self.hold_shift<=.025:raise ValueError('Invalid pre-balance shift')
        if not -.025<=self.hold_height<=0.:raise ValueError('Invalid pre-balance height change')
        self.hold_delta=np.array([self.hold_shift,0.,self.hold_height])
        self.hold_ready=not np.any(self.hold_delta)
        self.transfer_velocity_integral=np.zeros(2)

    def initialize_hold(self,est):
        if self.warm:
            self.baseplan['com_position']=est['com_position'].copy()
            self.hold_origin=est['com_position'].copy()
            self.baseplan['com_velocity']=np.zeros(3);self.warm=False
            if getattr(self.config,'measured_support_launch',False):
                feet=anchors_from_est(est);target=self.hold_origin.copy()
                target[0]=feet[:,0].mean()+.025
                fraction=float(getattr(self.config,'launch_support_fraction',.8))
                if not .6<=fraction<=.9:raise ValueError('Invalid measured launch support fraction')
                target[1]=fraction*feet[0,1]+(1-fraction)*self.hold_origin[1]
                crouch=float(getattr(self.config,'launch_crouch_m',.025))
                if not .015<=crouch<=.06:raise ValueError('Invalid measured launch crouch')
                target[2]-=crouch
                self.hold_delta=target-self.hold_origin
                if np.linalg.norm(self.hold_delta[:2])>.12:raise ValueError('Measured support shift outside bounded region')
                self.hold_ready=False

    def prepare(self,est,landing_targets_world=None,local_origin_xy=False,obstacle_height=None,enable_landing=True):
        if self.plan is not None:raise RuntimeError('Crossing preview already prepared')
        if not self.hold_ready:raise RuntimeError('Complete pre-balance shift before preparing crossing')
        self.initialize_hold(est);a=self.config;baseplan=self.baseplan
        anchors=np.array([est[k+'_ankle_position'] for k in ('right','left')])
        origin=np.array([0.,0.,np.mean([est[k+'_foot_position'][2] for k in ('right','left')])])
        if local_origin_xy:origin[:2]=anchors[:,:2].mean(0)
        local_feet=anchors-origin
        measured_launch=getattr(a,'measured_support_launch',False)
        if getattr(a,'measured_plan_start',False) or measured_launch:
            baseplan['com_position']=est['com_position'].copy()
        local_com=baseplan['com_position']-origin
        first_swing=a.swing;second_swing=getattr(a,'second_swing',None) or a.swing
        transfer=a.transfer;initial_velocity=None;landing_targets=None
        if landing_targets_world is not None:
            targets=np.asarray(landing_targets_world,dtype=float)
            if targets.shape!=(2,3) or not np.isfinite(targets).all():raise ValueError('Invalid strategy footholds')
            landing_targets=targets-origin
        if measured_launch:
            if a.planner!='preview':raise ValueError('Measured support launch requires preview feasibility solve')
            initial_velocity=est['com_velocity'].copy();omega=np.sqrt(9.81/local_com[2])
            xi=local_com[1]+initial_velocity[1]/omega
            stance_y=local_feet[0,1];next_y=local_feet[1,1]
            final_y=.5*(stance_y+next_y)
            target=next_y+(final_y-next_y)*np.exp(-omega*second_swing)
            if getattr(a,'launch_capture_footprints',False):
                if not .30<=first_swing<=.55:raise ValueError('Measured capture swing outside 0.30..0.55 s')
                width=.13
                predicted=stance_y+(xi-stance_y)*np.exp(omega*first_swing)
                left_y=predicted+.5*width*np.exp(-omega*second_swing)
                right_y=left_y-width
                if not stance_y+.045<=left_y<=.20 or not -.20<=right_y<=left_y-.045:
                    raise RuntimeError('Measured capture footholds outside reachable lateral region')
                landing_targets=local_feet.copy()
                landing_targets[1,:2]=[a.near+a.depth+a.margin,left_y]
                landing_targets[0,:2]=[a.near+a.depth+a.margin+.015,right_y]
            else:
                if xi-stance_y<=.002 or target<=xi:raise RuntimeError('Measured launch state cannot reach the opposite support')
                first_swing=float(np.log((target-stance_y)/(xi-stance_y))/omega)
                if not .25<=first_swing<=.55:raise RuntimeError('Measured launch timing outside 0.25..0.55 s')
            transfer=0.
        planner=CrossingPlan if a.planner=='preview' else QuasistaticCrossingPlan
        plan=planner(local_com,local_feet,far=a.near+a.depth-origin[0],height=a.height if obstacle_height is None else obstacle_height,clearance=a.clearance,landing_margin=a.margin,
            transfer=transfer,swing=first_swing,middle=a.middle,second_swing=second_swing,swing_profile=a.profile,
            x_delay=a.x_delay,
            landing_targets=local_feet if a.mode=='probe' and landing_targets is None else landing_targets,
            **(dict(crouch=a.crouch) if a.planner=='quasistatic' else dict(cop_outward_bias=0. if measured_launch else a.cop_bias,initial_velocity=initial_velocity)))
        reference_origin=origin;landing=None
        if a.dcm_landing and enable_landing:
            landing=DCMLanding(plan,width=a.final_width,tracking_gain=a.foot_tracking,adaptive_x=a.adaptive_x,filter_tau=a.dcm_filter_tau,
                final_forward_bias=getattr(a,'final_capture_forward_bias',0.),
                early_second_capture=getattr(a,'early_second_capture',False),lateral_capture_margin=getattr(a,'final_capture_lateral_margin',0.))
        elif a.capture and enable_landing:
            landing=CaptureLanding(plan,gain=a.capture,second_gain=a.capture,adapt_start=.15)
            landing.max_correction=a.capture_limit
            landing.adaptive_foot_width=True

        self.plan=plan;self.landing=landing;self.reference_origin=reference_origin

    def update(self,est,s,clock,active=False,dt=.002,balance_ready=True):
        if not np.isfinite([clock,dt]).all() or not 0<dt<=.015:raise ValueError('Invalid task timing')
        if active and self.plan is None:raise RuntimeError('Prepare preview before requesting a step')
        self.initialize_hold(est)
        if self.plan is None and np.any(self.hold_delta):
            if self.hold_clock is None and balance_ready:self.hold_clock=clock
            u=0. if self.hold_clock is None else float(np.clip((clock-self.hold_clock)/.8,0.,1.))
            self.baseplan['com_position']=self.hold_origin+self.hold_delta*u**3*(10-15*u+6*u*u)
            self.baseplan['com_velocity']=self.hold_delta*30*u*u*(1-u)**2/.8
            self.hold_ready=u>=1.
        a=self.config;baseplan=self.baseplan;plan=self.plan;landing=self.landing
        reference_origin=self.reference_origin;plan_clock=self.plan_clock
        gate_wait=self.gate_wait;gate_passed=self.gate_passed;gates=self.gates
        gate_fault=self.gate_fault;terminal=self.terminal;waiting_lift_target=None
        self.last_lift_wait=None;force_double_support=False;hold_coincident=False
        command={k:v.copy() for k,v in baseplan.items()}
        phase=0
        correction=np.zeros(3)
        if plan is not None and active:
            t=plan_clock
            if a.support_gate:
                for boundary in (0,1,2,3):
                    end=plan.ends[boundary]
                    if boundary in gate_passed or not t<=end<=t+dt+.00001:continue
                    check=continuous_sample(plan,end-1e-8)
                    support=0 if boundary==0 else 1 if boundary==2 else 1 if boundary==1 else 0
                    expected=check[1][:2]+check[2][:2]/plan.omega
                    actual=est['com_position'][:2]-reference_origin[:2]+est['com_velocity'][:2]/plan.omega
                    error=actual-expected
                    coincident=(boundary==2 and abs(plan.ends[2]-plan.ends[1])<1e-10)
                    from native_sensor_estimator import support_ready
                    ready,error=support_ready(est,expected+reference_origin[:2],plan.omega,support,
                        boundary in (0,2) and (not coincident or getattr(a,'strict_coincident_transfer',False)),check[4][support,2]+reference_origin[2])
                    gates.append([clock,boundary,float(ready),*error,gate_wait])
                    if ready:
                        gate_passed.add(boundary);gate_wait=0.;t=end+1e-8
                        # With zero middle double-support duration, landing
                        # and the next lift share one boundary. Landing contact
                        # qualifies both transitions. Do not silently omit the
                        # second transition from the audit.
                        if boundary==1 and abs(plan.ends[2]-end)<1e-10:
                            if getattr(a,'strict_coincident_transfer',False):
                                # Touchdown is not proof that COM/DCM is ready
                                # to unload the opposite foot. Keep genuine
                                # double support until the separate lift gate.
                                t=end-1e-8;hold_coincident=True;force_double_support=True
                                waiting_lift_target=expected+reference_origin[:2]
                            else:
                                gate_passed.add(2)
                                gates.append([clock,2,1.,*error,0.])
                    else:
                        gate_wait+=dt;t=end-1e-8
                        if boundary in (0,2) and (not coincident or getattr(a,'strict_coincident_transfer',False)):
                            waiting_lift_target=expected+reference_origin[:2]
                            if coincident:force_double_support=True
                        timeout=.35
                        if coincident and getattr(a,'strict_coincident_transfer',False):
                            timeout=float(getattr(a,'coincident_transfer_timeout_s',.35))
                            if not .35<=timeout<=1.5:raise ValueError('Invalid bounded double-support transfer timeout')
                        if gate_wait>timeout:gate_fault=True
                    break
            sample_time=t+a.feedback_prediction_ms*.001
            if a.support_gate and self.clamp_contact_prediction:
                sample_time=contact_safe_sample_time(plan,t,sample_time,gate_passed)
            ref=continuous_sample(plan,sample_time);phase=1 if ref[0]==1 else 2 if ref[0]==3 else 0
            if landing is not None:
                ref=landing.sample(sample_time,ref,dict(com=est['com_position']-reference_origin,
                    velocity=est['com_velocity'],time=clock,
                    acceleration=s.get('base_acc') if a.dcm_imu_acceleration else None,
                    feet=anchors_from_est(est)-reference_origin,
                    support_feet=np.array([est[k+'_foot_position'] for k in ('right','left')])-reference_origin))
            if force_double_support:
                ref=list(ref);ref[0]=2;ref[7]=[0,1]
                phase=0
            if ref[0]==4 and a.terminal_balance:
                if terminal is None:
                    if getattr(a,'terminal_controller','polynomial')=='exponential':
                        from exponential_capture_reference import ExponentialCaptureReference
                        terminal=ExponentialCaptureReference(plan.omega,height_target=float(plan.com0[2]),forward_bias=a.stand_forward,
                            vertical_mode=getattr(a,'terminal_vertical_mode','measured_stop'))
                    else:
                        terminal=DCMStandingReference(plan.omega) if getattr(a,'terminal_controller','polynomial')=='dcm' else TerminalBalanceReference(plan.omega,duration=a.balance_duration,forward_bias=a.stand_forward,
                            height_target=float(plan.com0[2]) if getattr(a,'terminal_height_mode','measured')=='planned' else None)
                if getattr(a,'terminal_controller','polynomial')=='exponential':
                    terminal.both_contacts=bool(np.asarray(est['foot_contacts']).reshape(2,2).any(1).all())
                ref=list(ref)
                ref[1],ref[2],ref[3]=terminal.sample(clock,est['com_position']-reference_origin,
                    est['com_velocity'],np.array([est[k+'_ankle_position'] for k in ('right','left')])-reference_origin)
            command.update(phase=np.array([phase]),mode=np.ones(1),
                com_position=ref[1]+reference_origin,com_velocity=ref[2])
            if getattr(a,'tracking_law','legacy')=='acceleration':
                corrected,correction=acceleration_com_velocity(ref,est['com_position']-reference_origin,
                    est['com_velocity'],phase,est['body_rot_matrix'])
                command['com_velocity']=corrected
            elif a.feedback:
                corrected,correction=corrected_com_velocity(ref,est['com_position']-reference_origin,
                    phase,command['body_rot_matrix'],gain=a.feedback)
                command['com_velocity']=corrected
            if phase and a.single_support=='support':
                from native_support_dynamics import support_velocity_task
                support=0 if phase==1 else 1
                # Use the same observable input in simulation and on board.
                # The live task worker has no support_points packet; silently
                # taking that simulation-only field gives a different law.
                point=est[('right','left')[support]+'_foot_position']
                velocity,acceleration=support_velocity_task(est['com_position'],est['com_velocity'],point,
                    plan.omega,ref[3],est['body_rot_matrix'])
                command['com_position'][:2]=est['com_position'][:2]
                velocity[2]=ref[2][2]
                command['com_velocity']=velocity
            if waiting_lift_target is not None and (getattr(a,'lift_wait_controller','legacy')=='dcm' or force_double_support):
                from native_lift_wait import lift_wait_velocity
                if phase!=0:raise RuntimeError('Lift-wait regulation requires double support')
                position,velocity,detail=lift_wait_velocity(est['com_position'],est['com_velocity'],
                    waiting_lift_target,np.array([est[k+'_foot_position'] for k in ('right','left')]),plan.omega,
                    rate=float(getattr(a,'coincident_dcm_rate',6.)) if force_double_support else 6.)
                command['com_position'][:2]=position[:2]
                command['com_velocity'][:2]=velocity[:2]
                self.last_lift_wait=detail
            integral_gain=float(getattr(a,'coincident_integral_gain',0.))
            if not 0.<=integral_gain<=10.:raise ValueError('Invalid bounded transfer integral gain')
            if integral_gain:
                if force_double_support:
                    actual_dcm=est['com_position'][:2]+est['com_velocity'][:2]/plan.omega
                    self.transfer_velocity_integral=np.clip(self.transfer_velocity_integral+
                        integral_gain*dt*(waiting_lift_target-actual_dcm),-.06,.06)
                else:self.transfer_velocity_integral*=np.exp(-dt/.2)
                command['com_velocity'][:2]+=self.transfer_velocity_integral
            for k,side in enumerate(('right','left')):
                command[side+'_foot_position']=ref[4][k]+reference_origin
                command[side+'_foot_velocity']=ref[5][k]
                command[side+'_foot_rot_matrix']=np.eye(3);command[side+'_foot_ang_rate']=np.zeros(3)
            plan_clock=t+dt if gate_wait==0 and not hold_coincident else t

        self.plan_clock=plan_clock;self.gate_wait=gate_wait;self.gate_fault=gate_fault
        self.terminal=terminal;self.last_correction=correction
        return command
