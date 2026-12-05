"""Sensor boundary, contact transitions and saved-KF stationary checks."""
import json
from pathlib import Path
import unittest
import numpy as np
from native_sensor_estimator import NativeSensorEstimator, BinaryContactFilter, support_ready

ROOT=Path(__file__).resolve().parents[3]


class SensorBoundaryChecks(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        from native_wbc_private import NativeWBCPrivate
        cls.repo=ROOT/'output/bruce_5cm_deployment_20261127/native_reference_test'
        cls.fixture=json.loads((ROOT/'output/bruce_5cm_deployment_20261127/restored_native_balance/complete_fixture.json').read_text())
        cls.controller=NativeWBCPrivate(cls.repo,cls.fixture)
        import Library.ROBOT_MODEL.BRUCE_kinematics as kin
        cls.kin=kin

    def packet(self,t=0.):
        return dict(timestamp_s=t,
            joint_positions=np.array(self.fixture['LEG_STATE']['joint_positions']),
            joint_velocities=np.zeros(10),imu_ang_rate=np.zeros(3),
            imu_acceleration=np.array([0.,0.,9.81]),foot_switches=np.ones(4,dtype=bool))

    def test_simulator_truth_fields_are_rejected(self):
        for forbidden in ('base_pos','base_vel','base_quat','normal_force'):
            observer=NativeSensorEstimator(self.repo,self.kin)
            packet=self.packet();packet[forbidden]=np.zeros(3)
            with self.assertRaises(ValueError):observer.update(packet)

    def test_stationary_saved_kf_does_not_drift(self):
        observer=NativeSensorEstimator(self.repo,self.kin)
        first=observer.update(self.packet())
        for i in range(1,200):last=observer.update(self.packet(i*.002))
        np.testing.assert_allclose(last['base_pos'],first['base_pos'],atol=1e-7)
        np.testing.assert_allclose(last['base_vel'],0,atol=1e-7)
        np.testing.assert_allclose(last['base_quat'],[1,0,0,0],atol=1e-7)

    def test_duplicate_sensor_packet_is_rejected(self):
        observer=NativeSensorEstimator(self.repo,self.kin)
        observer.update(self.packet())
        with self.assertRaises(ValueError):observer.update(self.packet())

    def test_near_freefall_has_no_gravity_direction_but_valid_gyro(self):
        observer=NativeSensorEstimator(self.repo,self.kin)
        packet=self.packet();packet['imu_acceleration'][:]=0.;packet['foot_switches'][:]=0
        packet['imu_ang_rate']=np.array([.01,0,0])
        observer.update(packet)
        packet['timestamp_s']=.002
        result=observer.update(packet)
        self.assertTrue(np.isfinite(result['base_quat']).all())
        self.assertGreater(result['base_quat'][1],0.)

    def test_invalid_contact_bits_are_rejected(self):
        observer=NativeSensorEstimator(self.repo,self.kin)
        packet=self.packet();packet['foot_switches']=np.array([0,0,1,2])
        with self.assertRaises(ValueError):observer.update(packet)

    def test_independent_switches_are_debounced(self):
        contacts=BinaryContactFilter()
        np.testing.assert_array_equal(contacts.update([1,0,0,1]),[0,0,0,0])
        np.testing.assert_array_equal(contacts.update([1,0,0,1]),[1,0,0,1])
        np.testing.assert_array_equal(contacts.update([0,0,0,1]),[1,0,0,1])
        np.testing.assert_array_equal(contacts.update([1,0,0,1]),[1,0,0,1])

    def test_phase_gate_requires_contact_and_dcm_alignment(self):
        estimate=dict(com_position=np.array([.1,0,.3]),com_velocity=np.zeros(3),
            foot_contacts=np.array([0,0,1,0]),left_ankle_position=np.array([.1,0,.024]))
        ready,_=support_ready(estimate,np.array([.1,0]),5.,1,True,.024)
        self.assertTrue(ready)
        estimate['com_velocity'][1]=.1
        self.assertFalse(support_ready(estimate,np.array([.1,0]),5.,1,True,.024)[0])
        estimate['foot_contacts'][:]=0
        self.assertFalse(support_ready(estimate,np.array([.1,.02]),5.,1,False,.024)[0])

    def test_contact_estimator_has_no_truth_input_and_stands_still(self):
        from rl_crossing_noarm_env import NOARM_URDF
        from native_contact_sensor_estimator import NativeContactSensorEstimator
        observer=NativeContactSensorEstimator(self.repo,self.kin,velocity_lead=1.,moving_orientation_gain=.0001)
        bad=self.packet();bad['base_vel']=np.ones(3)
        with self.assertRaises(ValueError):observer.update(bad)
        first=observer.update(self.packet())
        for i in range(1,200):last=observer.update(self.packet(i*.002))
        # The first two-sample contact debounce establishes floor anchors;
        # afterwards stationary no-slip odometry must remain stationary.
        for i in range(200,220):current=observer.update(self.packet(i*.002))
        np.testing.assert_allclose(current['base_pos'],last['base_pos'],atol=1e-7)
        np.testing.assert_allclose(current['base_vel'],0,atol=1e-7)

    def test_ground_reset_rejects_hanging_and_preserves_measured_attitude(self):
        from native_rolling_sensor_estimator import NativeRollingSensorEstimator
        from scipy.spatial.transform import Rotation
        observer=NativeRollingSensorEstimator(self.repo,self.kin,
            geometry=ROOT/'output/bruce_observable_crossing_20261128/native_sole_geometry.json')
        packet=self.packet();packet['foot_switches'][:]=0
        observer.update(packet)
        with self.assertRaises(RuntimeError):observer.reset_ground_frame()
        for i in range(1,3):observer.update(self.packet(i*.002))
        observer.R=Rotation.from_euler('xy',[.07,-.09]).as_matrix()
        attitude=observer.R.copy();position=observer.reset_ground_frame()
        np.testing.assert_array_equal(observer.R,attitude)
        np.testing.assert_array_equal(observer.odometry.velocity,np.zeros(3))
        self.assertEqual(observer.odometry.anchors,{})
        world_soles=[vertices@(attitude@observer.last_fk[14+17*k]).T+
            attitude@observer.last_fk[8+17*k]+position for k,vertices in enumerate(observer.odometry.vertices)]
        self.assertAlmostEqual(min(vertices[:,2].min() for vertices in world_soles),.0005)


if __name__=='__main__':unittest.main()
