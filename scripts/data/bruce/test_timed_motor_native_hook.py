"""Memory-only integration checks; never imports the robot SDK."""
import importlib.util,json,os,shutil,tempfile,time,unittest,hashlib
from pathlib import Path
from types import SimpleNamespace
import numpy as np
from bruce_hardware_frames import NATIVE_DH_TO_BEAR as D,NATIVE_BEAR_TO_DH as B,MOTOR_TO_DH_OFFSET as O

ROOT=Path(__file__).resolve().parents[3]/'output/bruce_timed_motor_20261128/onboard'


class Segment:
    def __init__(self,data=None):self.data=data or {};self.writes=[]
    def get(self):return {k:v.copy() for k,v in self.data.items()}
    def set(self,data,*args,**kwargs):self.writes.append({k:v.copy() for k,v in data.items()})


class HookTests(unittest.TestCase):
    def setup_hook(self,contacts=True):
        self.temp=tempfile.TemporaryDirectory();self.addCleanup(self.temp.cleanup)
        folder=Path(self.temp.name);self.folder=folder
        for name in ('trajectory.npz','control.json'):shutil.copy2(ROOT/name,folder/name)
        digest=hashlib.sha256((folder/'trajectory.npz').read_bytes()).hexdigest()
        (folder/'qualification.json').write_text(json.dumps(dict(allow_motor_trial=True,trajectory_sha256=digest)))
        (folder/'timed-activate.json').write_text('{}')
        self.old_env=os.environ.get('BRUCE_STATIONARY_TUNING_FILE')
        os.environ['BRUCE_STATIONARY_TUNING_FILE']=str(folder/'planner-tuning.json')
        def restore():
            if self.old_env is None:os.environ.pop('BRUCE_STATIONARY_TUNING_FILE',None)
            else:os.environ['BRUCE_STATIONARY_TUNING_FILE']=self.old_env
        self.addCleanup(restore)
        with np.load(folder/'trajectory.npz') as z:q=z['position_rad'][0].copy()
        now=time.time();mm=SimpleNamespace(
            LEG_COMMAND=Segment(),
            LEG_STATE=Segment(dict(time_stamp=np.array([now]),joint_positions=B@q+O,joint_velocities=np.zeros(10),voltage=np.array([16.2]))),
            SENSE_STATE=Segment(dict(time_stamp=np.array([now]),foot_contacts=np.ones(4) if contacts else np.zeros(4))),
            ESTIMATOR_STATE=Segment(dict(time_stamp=np.array([1.]),body_rot_matrix=np.eye(3),body_ang_rate=np.zeros(3))))
        spec=importlib.util.spec_from_file_location('isolated_timed_hook',ROOT/'timed_motor_native_hook.py')
        module=importlib.util.module_from_spec(spec);spec.loader.exec_module(module);module.HERE=folder
        module.install(SimpleNamespace(MM=mm))
        data=dict(BEAR_enable=np.ones(1),BEAR_mode=np.array([3.]),goal_positions=B@q+O,
                  goal_velocities=np.zeros(10),goal_torques=D.T@np.full(10,.1))
        return mm,data,q

    def test_first_force_write_keeps_initial_goals_and_single_writer(self):
        mm,data,q=self.setup_hook();mm.LEG_COMMAND.set(data)
        self.assertEqual(len(mm.LEG_COMMAND.writes),1)
        out=mm.LEG_COMMAND.writes[0]
        np.testing.assert_allclose(D@(out['goal_positions']-O),q,atol=1e-10)
        np.testing.assert_allclose(out['goal_velocities'],0,atol=1e-10)
        np.testing.assert_allclose(out['goal_torques'],data['goal_torques'],atol=1e-9)
        self.assertTrue((self.folder/'timed-start.json').exists())
        self.assertFalse(json.loads((self.folder/'timed-start.json').read_text())['walking_velocity_command_sent'])

    def test_missing_contact_retains_position_mode_without_force_write(self):
        mm,data,q=self.setup_hook(contacts=False);mm.LEG_COMMAND.set(data)
        mm.LEG_COMMAND.set(data)
        self.assertEqual(mm.LEG_COMMAND.writes,[])
        self.assertTrue((self.folder/'timed-waiting.json').exists())

    def test_disabled_input_cannot_activate(self):
        mm,data,q=self.setup_hook();data['BEAR_enable']=np.zeros(1);mm.LEG_COMMAND.set(data)
        self.assertEqual(mm.LEG_COMMAND.writes[0]['BEAR_enable'][0],0)
        self.assertFalse((self.folder/'timed-start.json').exists())


if __name__=='__main__':unittest.main()
