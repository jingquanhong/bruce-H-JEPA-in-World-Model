"""Native v0.0.5 math in private arrays for physics simulation, with no I/O."""
import importlib.util
import ast
from pathlib import Path
import sys
import types
import numpy as np
from check_native_crossing_reference import native_generator


def load_source_models(repo):
    parent=__import__('importlib').import_module('Library.ROBOT_MODEL')
    for name,filename in (('BRUCE_kinematics','BRUCE_KINEMATICS_AOT.py'),
                          ('BRUCE_dynamics','BRUCE_DYNAMICS_AOT.py')):
        fullname='Library.ROBOT_MODEL.'+name
        spec=importlib.util.spec_from_file_location(fullname,repo/'Library/ROBOT_MODEL'/filename)
        module=importlib.util.module_from_spec(spec);sys.modules[fullname]=module
        setattr(parent,name,module)
        # These copies are evaluated as Python math in an offline simulator.
        # Drop the AOT packaging decorators; importing pycc here unnecessarily
        # invokes setuptools after Genesis has imported stdlib distutils.
        tree=ast.parse(Path(spec.origin).read_text(),filename=spec.origin)
        kept=[]
        for node in tree.body:
            if isinstance(node,ast.ImportFrom) and node.module=='numba.pycc':continue
            if isinstance(node,ast.Assign) and any(isinstance(t,ast.Name) and t.id=='cc' for t in node.targets):continue
            if isinstance(node,ast.If) and '__name__' in ast.unparse(node.test):continue
            if isinstance(node,(ast.FunctionDef,ast.AsyncFunctionDef)):
                node.decorator_list=[d for d in node.decorator_list if not ast.unparse(d).startswith('cc.export')]
            kept.append(node)
        tree.body=kept
        exec(compile(ast.fix_missing_locations(tree),spec.origin,'exec'),module.__dict__)


def build_native_state_model(repo):
    """Saved FK/dynamics equations only; no WBC, robot memory or I/O."""
    import Library.ROBOT_MODEL.BRUCE_kinematics as kin
    import Library.ROBOT_MODEL.BRUCE_dynamics as dyn
    source=(repo/'Startups/run_estimation.py').read_text()
    first=source.split('        # get leg joint states\n')[1].split('        # state estimation\n')[0]
    second=source.split('        # compute robot forward kinematics\n')[1].split('        _t = time.time()\n        MM.ESTIMATOR_STATE.set')[0]
    body=first+second
    # Use original kinematic/dynamic expressions, supplied a simulation
    # sensor state instead of calling its live KF or shared-memory input.
    body='\n'.join(line[8:] if line.startswith('        ') else line for line in body.splitlines())
    pre='def estimate(q,dq,R_wb,p_wb,w_bb,v_bb,contacts,t,leg_fk=None):\n'
    pre+='    leg_data=dict(joint_positions=q,joint_velocities=dq)\n'
    pre+='    estimation_data={};elapsed_time=t;a_wb=np.zeros(3);v_wb=R_wb@v_bb;yaw_angle=np.arctan2(R_wb[1,0],R_wb[0,0])\n'
    pre+='    Bruce=types.SimpleNamespace(get_time=lambda:0.,foot_contacts=contacts)\n'
    namespace=dict(np=np,kin=kin,dyn=dyn,types=types,time=__import__('time'))
    tree=ast.parse(pre+'\n'.join('    '+line for line in body.splitlines())+'\n    return estimation_data\n')
    class CachedLegFK(ast.NodeTransformer):
        def visit_Call(self,node):
            if isinstance(node.func,ast.Attribute) and isinstance(node.func.value,ast.Name) and node.func.value.id=='kin' and node.func.attr=='legFK':
                return ast.IfExp(test=ast.Compare(left=ast.Name(id='leg_fk',ctx=ast.Load()),ops=[ast.IsNot()],comparators=[ast.Constant(None)]),
                    body=ast.Name(id='leg_fk',ctx=ast.Load()),orelse=node)
            return self.generic_visit(node)
    tree=CachedLegFK().visit(tree)
    exec(compile(ast.fix_missing_locations(tree),'<native-estimator-math>','exec'),namespace)
    return namespace['estimate']


class NativeWBCPrivate:
    def __init__(self,repo,fixture,source_models=True,contact_aware=False,stance_pitch_weight=0.,stance_yaw_constraint=False,stance_yaw_preparation_only=False,restore_unloaded=False):
        sys.path.insert(0,str(repo))
        if source_models:load_source_models(repo)
        if importlib.util.find_spec('termcolor') is None:
            color=types.ModuleType('termcolor');color.colored=lambda text,*args,**kwargs:text
            sys.modules['termcolor']=color
        self.generator,self.mm,self.clock=native_generator(repo,fixture,fixed_pattern=True,contact_aware=contact_aware,stance_pitch_weight=stance_pitch_weight,stance_yaw_constraint=stance_yaw_constraint,stance_yaw_preparation_only=stance_yaw_preparation_only,restore_unloaded=restore_unloaded)
        self.estimate=build_native_state_model(repo);self.steps=0
        self.restore_unloaded=restore_unloaded;self.unloaded_recovery_commands=0

    def set_state(self,state,leg_fk=None):
        from scipy.spatial.transform import Rotation
        from native_coordinate_kernels import urdf_to_native_state
        q=np.asarray(state['dof_pos'][6:16]);dq=np.asarray(state['dof_vel'][6:16])
        native,velocity=urdf_to_native_state(q.copy(),dq.copy())
        R=Rotation.from_quat(np.r_[state['base_quat'][1:],state['base_quat'][0]]).as_matrix()
        contacts=np.asarray(state.get('foot_switches',np.repeat(state['contact'],2)),dtype=float)
        est=self.estimate(native,velocity,R,np.asarray(state['base_pos']),R.T@state['base_ang'],R.T@state['base_vel'],contacts,self.clock[0],leg_fk)
        self.mm.ESTIMATOR_STATE.set(est)
        self.mm.LEG_STATE.set(dict(joint_positions=native,joint_velocities=velocity))
        return est

    def command(self,state,plan,estimated=None):
        self.clock[0]=.6+self.steps*.002;self.steps+=1
        est=self.set_state(state) if estimated is None else estimated
        self.mm.PLANNER_COMMAND.set(plan)
        result=next(self.generator)
        if result['qp_status']=='setup':
            self.clock[0]+=.002
            result=next(self.generator)
        if self.restore_unloaded and int(plan['phase'][0])==0:
            contacts=np.asarray(est['foot_contacts']).reshape(2,2).any(1)
            if contacts.any() and not contacts.all():
                import Library.ROBOT_MODEL.BRUCE_kinematics as kin
                from native_swing_velocity import consistent_swing_velocity
                for side in np.flatnonzero(~contacts):
                    name=('right','left')[side];R=est['body_rot_matrix'];relative=R.T@(plan[name+'_foot_position']-est['body_position'])
                    orientation=R.T@plan[name+'_foot_rot_matrix']
                    goal=kin.legIK_ankle(relative,orientation[:,0],+1 if side==0 else -1)
                    measured=self.mm.LEG_STATE.get()['joint_positions'][side*5:side*5+5]
                    result['position'][side*5:side*5+5]=measured+np.clip(np.asarray(goal)-measured,-.08,.08)
                    result['velocity'][side*5:side*5+5]=consistent_swing_velocity(kin,result['position'],side,
                        R,est['body_velocity'],est['body_ang_rate'],plan[name+'_foot_velocity'],
                        plan[name+'_foot_rot_matrix'],plan[name+'_foot_ang_rate'],damped=True)
                    self.unloaded_recovery_commands+=1
        if getattr(self,'consistent_swing_velocity',False) or getattr(self,'stance_yaw_zero_ff',False):
            from native_swing_velocity import condition_native_command
            import Library.ROBOT_MODEL.BRUCE_kinematics as kin
            corrected=condition_native_command(kin,dict(goal_positions=result['position'],goal_velocities=result['velocity'],goal_torques=result['torque']),est,plan,
                consistent_swing=getattr(self,'consistent_swing_velocity',False),stance_yaw_zero_ff=getattr(self,'stance_yaw_zero_ff',False))
            result['velocity']=corrected['goal_velocities']
            result['torque']=corrected['goal_torques']
        from bruce_hardware_frames import NATIVE_DH_TO_BEAR,NATIVE_BEAR_TO_DH,MOTOR_TO_DH_OFFSET
        return np.r_[NATIVE_BEAR_TO_DH.T@result['torque'],
                     NATIVE_DH_TO_BEAR@(result['position']-MOTOR_TO_DH_OFFSET),
                     NATIVE_DH_TO_BEAR@result['velocity']],est,result
