"""Private cooperative execution of BRUCE's open-source three-step DCM gait.

The upstream planner runs against already-private NativeWBC memory and simulated
time. Sleeping/spinning becomes cooperative yield; live thread-health checks
are irrelevant here. Physical motor/contact/tilt guards remain in the harness.
No serial connection, root support, pose writer or recorded future is used.
"""
import ast,inspect,types,os
import numpy as np


def private_planner(config):
    import Play.Walking.high_level as native
    import Startups.memory_manager as mm
    if native.MM is not mm:raise ValueError('Native gait must use the private memory instance')
    tree=ast.parse(inspect.getsource(native.main_loop));node=tree.body[0]
    class Cooperative(ast.NodeTransformer):
        def visit_Expr(self,node):
            text=ast.unparse(node)
            if text.startswith('time.sleep('):return ast.Expr(value=ast.Yield(value=ast.Constant(None)))
            return self.generic_visit(node)
        def visit_If(self,node):
            if 'Bruce.thread_error()' in ast.unparse(node.test):return ast.Pass()
            return self.generic_visit(node)
        def visit_While(self,node):
            if len(node.body)==1 and isinstance(node.body[0],ast.Pass):
                node.body=[ast.Expr(value=ast.Yield(value=ast.Constant(None)))]
            return self.generic_visit(node)
    tree=Cooperative().visit(tree)
    namespace=dict(native.__dict__)
    # The saved crossing stand is about 2cm ahead of the foot midpoint. Use
    # the upstream gait's own ka parameter to preserve that support posture.
    period=float(getattr(config,'native_gait_period_s',.24))
    if not .20<=period<=.5:raise ValueError('Native gait timing outside the declared experiment envelope')
    lift=float(getattr(config,'native_foot_lift_m',.045));forward=float(getattr(config,'native_stance_forward_fraction',.5))
    namespace.update(zm_l=lift,zm_r=lift,ka=forward,Ts=period,Ts_min=.8333333333*period,
        Ts_max=1.1666666667*period,Tzm=period*.4166666667)
    def dense(values):
        from scipy import sparse
        values=np.asarray(values);n,m=values.shape
        return sparse.csc_matrix((values.T.ravel(),np.tile(np.arange(n),m),np.arange(m+1)*n),shape=values.shape)
    # Native OSQP assumes a fixed sparse pattern, including structural zeros.
    class SparsePattern(ast.NodeTransformer):
        def visit_Call(self,node):
            if ast.unparse(node.func)=='sparse.csc_matrix':node.func=ast.Name(id='private_dense',ctx=ast.Load())
            return self.generic_visit(node)
    tree=SparsePattern().visit(tree);namespace['private_dense']=dense
    exec(compile(ast.fix_missing_locations(tree),inspect.getsourcefile(native)+'<offline-cooperative>','exec'),namespace)
    return namespace['main_loop'](),mm


class NativeDetourTasks:
    def __init__(self,config,baseplan,**kwargs):
        self.config=config;self.baseplan=baseplan;self.generator=None;self.mm=None
        self.plan=None;self.landing=None;self.terminal=None;self.reference_origin=None
        self.plan_clock=0.;self.gate_fault=False;self.gates=[];self.last_correction=np.zeros(3)
        self.stage=0;self.strategy_events=[];self.target_y=config.bypass_lateral_m
        self.start_x=None;self.velocity_integral=np.zeros(2)
        self.heading=float(getattr(config,'detour_heading_rad',0.))
        if self.heading:self.stage=-1
        self.turn_anchor=None;self.forward_y=None
        self.settled_since=None;self.last_event_save=-1.;self.saved_stage=None
        self.double_support_absent_ticks=0;self.landing_recovery_calls=0
        os.environ['BRUCE_STATIONARY_SMOOTH_STOP']='1'

    def prepare(self,est):
        # Interface metadata only. The actual optimizer is upstream's rolling
        # three-step DCM QP, not the finite two-foot CrossingPlan.
        self.plan=types.SimpleNamespace(com0=est['com_position'].copy(),velocity0=est['com_velocity'].copy(),
            ends=np.zeros(5),cop_outward_bias=0.)
        self.start_x=float(est['com_position'][0])+.01
        self.strategy_events.append(dict(stage=0,kind='native_lateral',target_y=self.target_y))

    def diagonal_input(self,est,feet,clock,active):
        yaw=float(np.arctan2(est['body_rot_matrix'][1,0],est['body_rot_matrix'][0,0]));c,s=np.cos(yaw),np.sin(yaw)
        rotation=np.array([[c,-s],[s,c]]);position=est['com_position'][:2]
        velocity=np.zeros(2);yaw_rate=0.;mode=1. if active else 0.
        if not active:return mode,velocity,yaw_rate
        if self.stage==-1:
            if self.turn_anchor is None:self.turn_anchor=position.copy()
            velocity=rotation.T@np.clip(.8*(self.turn_anchor-position),-.04,.04)
            yaw_rate=float(np.clip(.8*(self.heading-yaw),-.3,.3))
            if abs(yaw-self.heading)<.06:
                self.stage=0;self.strategy_events.append(dict(stage=0,clock=clock,kind='diagonal_forward'))
        elif self.stage==0:
            velocity[0]=.08;yaw_rate=float(np.clip(.8*(self.heading-yaw),-.2,.2))
            if feet[:,1].min()>self.config.obstacle_width/2+.018 and position[1]>=self.target_y:
                self.stage=1;self.turn_anchor=position.copy()
                self.strategy_events.append(dict(stage=1,clock=clock,kind='turn_back'))
        elif self.stage==1:
            velocity=rotation.T@np.clip(.8*(self.turn_anchor-position),-.04,.04)
            yaw_rate=float(np.clip(-.8*yaw,-.3,.3))
            if abs(yaw)<.06:
                self.stage=2;self.forward_y=float(position[1]);self.strategy_events.append(dict(stage=2,clock=clock,kind='forward'))
        elif self.stage==2:
            velocity=rotation.T@np.array([.10,np.clip(.8*(self.forward_y-position[1]),-.04,.04)])
            yaw_rate=float(np.clip(-.8*yaw,-.2,.2))
            if position[0]>self.config.near+self.config.depth+.11:
                self.stage=3;self.strategy_events.append(dict(stage=3,clock=clock,kind='native_stop'))
        else:mode=0.
        return mode,velocity,yaw_rate

    def update(self,est,s,clock,active=False,**kwargs):
        if self.generator is None:self.generator,self.mm=private_planner(self.config)
        feet=np.array([est[k+'_ankle_position'] for k in ('right','left')])
        width=float(self.config.obstacle_width)
        if width>.11:raise ValueError('Native bypass test requires a narrow observed obstacle')
        velocity=np.zeros(2);mode=0.
        yaw_rate=0.
        if self.heading:mode,velocity,yaw_rate=self.diagonal_input(est,feet,clock,active)
        elif active:
            mode=1.
            if self.stage==0:
                velocity[0]=np.clip(.8*(self.start_x-est['com_position'][0]),-.03,.08)
                velocity[1]=np.clip(.8*(self.target_y-est['com_position'][1]),-.04,.06)
                if feet[:,1].min()>width/2+.018 and est['com_position'][1]>.10:
                    self.stage=1;self.strategy_events.append(dict(stage=1,clock=clock,kind='native_lateral_brake' if getattr(self.config,'settle_between_waypoints',False) else 'native_forward',feet=feet.tolist()))
            if getattr(self.config,'settle_between_waypoints',False):
                if self.stage==1:
                    mode=0.;velocity[:]=0.
                    contacts=np.asarray(est['foot_contacts']).reshape(2,2).any(1)
                    stable=contacts.all() and np.linalg.norm(est['com_velocity'][:2])<.06 and est['body_rot_matrix'][2,2]>.995
                    self.settled_since=clock if stable and self.settled_since is None else self.settled_since if stable else None
                    if self.settled_since is not None and clock-self.settled_since>=.2:
                        self.stage=2;self.forward_y=float(est['com_position'][1])
                        self.strategy_events.append(dict(stage=2,clock=clock,kind='native_forward_after_settling'))
                elif self.stage==2:
                    velocity[0]=float(getattr(self.config,'native_forward_speed',.05))
                    velocity[1]=np.clip(.8*(self.forward_y-est['com_position'][1]),-.025,.025)
                    if feet[:,0].min()>self.config.near+self.config.depth+.065:
                        self.stage=3;self.strategy_events.append(dict(stage=3,clock=clock,kind='native_stop'))
                if self.stage==3:mode=0.;velocity[:]=0.
            else:
                if self.stage==1:
                    velocity[0]=float(getattr(self.config,'native_forward_speed',.08));velocity[1]=np.clip(.8*(self.target_y-est['com_position'][1]),-.04,.04)
                    if est['com_position'][0]>self.config.near+self.config.depth+.11:
                        self.stage=2;self.strategy_events.append(dict(stage=2,clock=clock,kind='native_stop'))
                if self.stage==2:mode=0.;velocity[:]=0.
        self.mm.USER_COMMAND.set(dict(mode=np.array([mode]),com_xy_velocity=velocity,
            yaw_rate=np.array([yaw_rate]),foot_clearance=np.array([.13])))
        next(self.generator)
        self.plan_clock=clock if active else 0.
        command=self.mm.PLANNER_COMMAND.get()
        if command['phase'][0]!=0:
            requested=command['com_velocity'][:2].copy()
            error=requested-est['com_velocity'][:2]
            self.velocity_integral=np.clip(self.velocity_integral+.3*.002*error,-.04,.04)
            command['com_velocity'][:2]+=np.clip(error,-.05,.05)+self.velocity_integral
        else:self.velocity_integral[:]=0.
        if getattr(self.config,'recover_unloaded_landing',False):
            contact=np.asarray(est['foot_contacts']).reshape(2,2).any(1)
            missing=int((~contact).sum())
            needs_landing=int(command['phase'][0])==0 and missing==1
            self.double_support_absent_ticks=self.double_support_absent_ticks+1 if needs_landing else 0
            if self.double_support_absent_ticks>=3:
                # A commanded double stance is not a measured landing. With
                # no contact, its zero-weight swing task leaves the leg free.
                # Keep the actual supporting leg and lower/damp the other via
                # ordinary native foot tasks, recorded in the returned action.
                active=int(np.flatnonzero(~contact)[0]);side=('right','left')[active]
                position=np.asarray(est[side+'_ankle_position']).copy()
                position[2]=max(float(command[side+'_foot_position'][2]),position[2]-.008)
                command['phase']=np.array([2. if active==0 else 1.]);command['mode']=np.ones(1)
                command[side+'_foot_position']=position
                command[side+'_foot_velocity']=np.array([0.,0.,-.08])
                self.landing_recovery_calls+=1
        from pathlib import Path
        import json
        if clock-self.last_event_save>=.05 or self.saved_stage!=self.stage:
            self.last_event_save=clock;self.saved_stage=self.stage
            (Path(self.config.out)/'native_detour_events.json').write_text(json.dumps(dict(
            events=self.strategy_events,clock_s=clock,stage=self.stage,landing_recovery_calls=self.landing_recovery_calls,
            native_profile=dict(swing_peak_m=float(getattr(self.config,'native_foot_lift_m',.045)),
                gait_period_s=float(getattr(self.config,'native_gait_period_s',.24)),
                stance_forward_fraction=float(getattr(self.config,'native_stance_forward_fraction',.5)),
                velocity_p_correction=1.,velocity_i_gain=.3)),indent=2))
        return command
