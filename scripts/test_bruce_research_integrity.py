"""Regression checks for research labels, invalid forecasts and frame semantics."""
from pathlib import Path
from tempfile import TemporaryDirectory
import json,sys,unittest
import numpy as np
ROOT=Path(__file__).resolve().parents[1];sys.path[:0]=[str(ROOT/'scripts'),str(ROOT/'scripts/data/bruce')]
from export_native_crossing_hjepa import export
from hjepa_predictive_feedback import native_estimate,ImaginedStateInvalid,propagate_proprio


class IntegrityChecks(unittest.TestCase):
    def test_software_errors_are_not_physical_failure_data(self):
        for outcome in ('software_error','interrupted'):
            with self.subTest(outcome=outcome),TemporaryDirectory() as d:
                p=Path(d);run=p/'run';run.mkdir();(run/'result.json').write_text(json.dumps(dict(outcome=outcome)))
                with self.assertRaisesRegex(ValueError,'not a physical failure sample'):export([run],p/'data.h5')
                self.assertFalse((p/'data.h5').exists());self.assertFalse((p/'data.partial').exists())

    def test_bypass_cannot_silently_enter_crossing_dataset(self):
        with TemporaryDirectory() as d:
            p=Path(d);run=p/'run';run.mkdir()
            (run/'result.json').write_text(json.dumps(dict(outcome='support_gate_timeout',strategy=dict(type='bypass'))))
            with self.assertRaisesRegex(ValueError,'Unexpected strategy'):export([run],p/'data.h5')
            self.assertFalse((p/'data.h5').exists())

    def test_invalid_model_state_does_not_reach_estimator(self):
        def forbidden(*args):raise AssertionError('Invalid state reached native estimator')
        for p in [np.full(35,np.nan),np.zeros(35)]:
            with self.assertRaises(ImaginedStateInvalid):native_estimate(p,forbidden,0.)

    def test_coarse_bridge_uses_observed_velocities_and_world_gyro(self):
        p=np.zeros((1,35));p[:,20]=1.;p[:,10:20]=.2;p[:,24:27]=[0.,0.,1.];p[:,27:30]=[.1,.2,.3]
        q=propagate_proprio(p,.04)
        np.testing.assert_allclose(q[0,:10],.008)
        np.testing.assert_allclose(q[0,32:35],[.004,.008,.012])
        np.testing.assert_allclose(q[0,20:24],[np.cos(.02),0.,0.,np.sin(.02)],atol=1e-12)
        np.testing.assert_array_equal(p[0,:10],np.zeros(10))

    def test_final_invalid_forecast_is_filtered_before_geometry_scoring(self):
        from hjepa_predictive_feedback import forecast_validity
        p=np.zeros((2,2,35));p[:,:,:10]=[0.,.51,0.,-1.,.49,0.,.51,0.,-1.,.49];p[:,:,20]=1.
        p[1,-1,20]=.1
        latent=np.zeros((2,2,99));latent[:,:,-35:]=p
        valid,reasons=forecast_validity({1:latent},{'stats':{'proprio':{'mean':np.zeros(35),'std':np.ones(35)}}})
        np.testing.assert_array_equal(valid,[True,False]);self.assertIn('quaternion',reasons[1])

    def test_rejected_imagination_keeps_reference_and_is_not_motor_failure(self):
        from types import SimpleNamespace
        from unittest.mock import patch
        from hjepa_predictive_supervisor import PredictiveSupervisor
        with TemporaryDirectory() as directory:
            c=PredictiveSupervisor.__new__(PredictiveSupervisor)
            c.out=Path(directory);c.b=SimpleNamespace(save_json=lambda p,d:p.write_text(json.dumps(d)))
            c.config=SimpleNamespace(hjepa_replanning_interval=.08,hjepa_candidate_mode='full')
            c.execution_mode='option';c.committed_option=None;c.lift_selected=False;c.proposal=None
            c.pixels=np.zeros((9,64,64,3),dtype='u1');c.proprio=np.zeros((9,35));c.actions=np.zeros((8,130))
            c.last_choice=-1e6;c.target_bias=np.array([.01,-.01]);c.decisions=[];c.checkpoint_sha='unit-test'
            c.model=None;c.cfg=None;c.artifact=None;c.device='cpu';c.estimate=None;c.coarse_steps=12;c.state_decoders=None
            task=SimpleNamespace(plan=SimpleNamespace(ends=[1.,1.5,1.5,2.,3.6],height=.06),plan_clock=.9,
                config=SimpleNamespace(feedback_prediction_ms=6.))
            with patch('hjepa_predictive_supervisor.coupled_candidates',side_effect=ImaginedStateInvalid('unusable predicted orientation')):
                c.choose(task,{}, {},2.9)
            np.testing.assert_array_equal(c.target_bias,[.01,-.01]);self.assertEqual(task.plan.height,.06)
            event=c.decisions[-1];self.assertIsNone(event['selected_index']);self.assertFalse(event['actual_motor_fault'])
            self.assertTrue(event['existing_reference_retained'])

    def test_hierarchy_transfers_the_latest_trained_common_subgoal(self):
        from hjepa_predictive_feedback import top_down_score
        class IdentityEncoder:
            def encode(self,value):return dict(embed_0=value['pixels'])
        class Model:
            num_levels=3
            def get_level(self,level):return IdentityEncoder()
        predictions={k:np.zeros((2,12,1),dtype='f4') for k in (1,2,3)}
        predictions[3][1,-1,0]=5.;predictions[3][0,5,0]=10.
        predictions[2][:,-1,0]=[8.,10.];predictions[2][1,5,0]=7.
        predictions[1][:,-1,0]=[9.,7.]
        goals={k:np.zeros(1,dtype='f4') for k in (1,2,3)}
        legacy,_=top_down_score(Model(),predictions,goals,np.zeros(2),'cpu')
        trained,info=top_down_score(Model(),predictions,goals,np.zeros(2),'cpu',alignment='trained_overlap')
        self.assertEqual(int(np.argmin(legacy)),0);self.assertEqual(int(np.argmin(trained)),1)
        np.testing.assert_allclose([e['future_s'] for e in info['subgoals']],[.48,.24])
        self.assertEqual(info['subgoals'][1]['upper_candidate'],1)

    def test_mujoco_free_joint_gyro_transform(self):
        import mujoco
        from scipy.spatial.transform import Rotation
        xml='<mujoco><worldbody><body name="root"><freejoint/><geom type="sphere" size=".1" mass="1"/></body></worldbody></mujoco>'
        m=mujoco.MjModel.from_xml_string(xml);d=mujoco.MjData(m)
        R=Rotation.from_euler('xyz',[.3,-.4,.7]);q=R.as_quat();d.qpos[3:7]=np.r_[q[3],q[:3]];d.qvel[3:6]=[.2,.4,-.3]
        mujoco.mj_forward(m,d);actual=np.zeros(6)
        mujoco.mj_objectVelocity(m,d,mujoco.mjtObj.mjOBJ_BODY,1,actual,0)
        np.testing.assert_allclose(actual[:3],R.as_matrix()@d.qvel[3:6],atol=1e-12)


if __name__=='__main__':unittest.main()
