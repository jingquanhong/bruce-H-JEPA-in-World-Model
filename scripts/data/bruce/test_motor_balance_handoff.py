"""No-hardware checks for balance gates, force continuity and full phase flow."""
import importlib.util,json,os,tempfile,unittest,hashlib
from pathlib import Path
from types import SimpleNamespace
import numpy as np
from scipy.spatial.transform import Rotation
from motor_balance_handoff import StableBalanceGate,total_torque,measured_pose_equivalent,blend_total_torque
from bruce_hardware_frames import NATIVE_BEAR_TO_DH as B,NATIVE_DH_TO_BEAR as D,MOTOR_TO_DH_OFFSET as O

ROOT=Path(os.environ.get('BRUCE_BALANCED_BUNDLE',str(Path(__file__).resolve().parents[3]/'output/bruce_timed_motor_20261128/onboard_v2')))

class Segment:
    def __init__(self,data=None):self.data=data or {};self.count=0
    def get(self):return {k:np.asarray(v).copy() for k,v in self.data.items()}
    def set(self,data,*args,**kwargs):self.data.update(data);self.count+=1

def load(name):
    spec=importlib.util.spec_from_file_location(name,ROOT/(name+'.py'))
    module=importlib.util.module_from_spec(spec);spec.loader.exec_module(module);return module

class BalanceTests(unittest.TestCase):
    def test_instability_restarts_full_window(self):
        gate=StableBalanceGate(seconds=1.)
        def tick(t,contacts=(1,1),tilt=0,ready=True):
            return gate.update(t,contacts,tilt,np.zeros(3),np.zeros(10),ready)
        self.assertFalse(tick(0));self.assertFalse(tick(.9));self.assertFalse(tick(1.,(1,0)))
        self.assertFalse(tick(2));self.assertFalse(tick(2.9));self.assertFalse(tick(3.,tilt=8))
        self.assertFalse(tick(4));self.assertFalse(tick(4.9,ready=False));self.assertFalse(tick(5))
        self.assertTrue(tick(6.01))

    def test_force_preserved_when_switching_from_native_pose_goals(self):
        q=np.linspace(.2,1.,10);v=np.linspace(-.2,.2,10)
        native=np.r_[np.ones(10),q+.2,v-.3]
        equivalent=measured_pose_equivalent(native,q,v)
        np.testing.assert_allclose(equivalent[10:20],q)
        np.testing.assert_allclose(total_torque(equivalent,q,v),total_torque(native,q,v))
        end=np.r_[np.full(10,.2),q-.15,v+.1]
        for w in (0.,.25,.5,.75,1.):
            out=blend_total_torque(equivalent,end,q,v,w)
            np.testing.assert_allclose(out[10:],equivalent[10:])
            np.testing.assert_allclose(total_torque(out,q,v),(1-w)*total_torque(equivalent,q,v)+w*total_torque(end,q,v))

    def test_support_phase_mapping_matches_native_estimator(self):
        planner=load('timed_balance_planner')
        self.assertEqual(planner.native_phase([1,1]),0)
        self.assertEqual(planner.native_phase([1,0]),1)
        self.assertEqual(planner.native_phase([0,1]),2)
        with self.assertRaises(ValueError):planner.native_phase([0,0])

    def test_complete_private_memory_session_returns_original_balance_writer(self):
        # Kinematic fixture follows the reference; this checks interfaces and
        # transitions only, not physical balance or sim-to-real reliability.
        hook=load('balanced_motor_native_hook')
        with tempfile.TemporaryDirectory() as name:
            p=Path(name)
            for n in ('trajectory.npz','control.json'):(p/n).symlink_to(ROOT/n)
            (p/'qualification.json').write_text(json.dumps(dict(allow_motor_trial=True,
                trajectory_sha256=hashlib.sha256((ROOT/'trajectory.npz').read_bytes()).hexdigest())))
            previous=os.environ.get('BRUCE_STATIONARY_TUNING_FILE')
            os.environ['BRUCE_STATIONARY_TUNING_FILE']=str(p/'planner-tuning.json')
            try:
                hook.HERE=p;clock=[100.]
                hook.time=SimpleNamespace(monotonic=lambda:clock[0],time=lambda:100000.+clock[0])
                with np.load(ROOT/'trajectory.npz') as z:a={k:z[k].copy() for k in z.files}
                q=a['position_rad'][0];v=np.zeros(10)
                mm=SimpleNamespace(LEG_COMMAND=Segment(),
                    LEG_STATE=Segment(),SENSE_STATE=Segment(),ESTIMATOR_STATE=Segment(),
                    THREAD_STATE=Segment(dict(high_level=np.ones(1))))
                hook.install(SimpleNamespace(MM=mm));stages=set();start=None;post_count=0
                for j in range(6500):
                    elapsed=0 if start is None else clock[0]-start
                    i=min(max(0,int(np.searchsorted(a['time_s'],elapsed)-1)),len(a['time_s'])-1)
                    if start is not None:
                        q=a['position_rad'][i];v=a['velocity_rad_s'][i] if elapsed<a['time_s'][-1] else np.zeros(10)
                    quat=a['body_quat_xyzw'][i];R=Rotation.from_quat(quat).as_matrix()
                    stamp=100000.+clock[0]
                    mm.LEG_STATE.data=dict(joint_positions=B@q+O,joint_velocities=B@v,voltage=np.array([16.1]),time_stamp=np.array([stamp]))
                    mm.SENSE_STATE.data=dict(foot_contacts=np.ones(4),time_stamp=np.array([stamp]))
                    mm.ESTIMATOR_STATE.data=dict(body_rot_matrix=R,body_ang_rate=np.zeros(3),time_stamp=np.array([j*.002]))
                    incoming=dict(goal_positions=B@q+O,goal_velocities=B@v,goal_torques=np.zeros(10),
                                  BEAR_enable=np.ones(1),BEAR_mode=np.array([3.]),damping=np.zeros(1))
                    mm.LEG_COMMAND.set(incoming)
                    status=p/'timed-state.json'
                    if status.exists():
                        state=json.loads(status.read_text());stages.add(state['stage'])
                        if state['trajectory_start_monotonic'] is not None:start=state['trajectory_start_monotonic']
                        if state['stage']=='landing_wait':(p/'balanced-planner-ready').touch()
                        if state['stage']=='post_balance':
                            post_count+=1
                            np.testing.assert_allclose(mm.LEG_COMMAND.data['goal_torques'],incoming['goal_torques'],atol=1e-8)
                            if post_count>550:break
                    clock[0]+=.002
                self.assertEqual(stages,{'pre_balance','motor_crossing','landing_wait','handoff_balance','post_balance'})
                self.assertTrue(state['native_balance_settled'])
                self.assertFalse((p/'timed-fault.json').exists())
            finally:
                if previous is None:os.environ.pop('BRUCE_STATIONARY_TUNING_FILE',None)
                else:os.environ['BRUCE_STATIONARY_TUNING_FILE']=previous

if __name__=='__main__':unittest.main()
