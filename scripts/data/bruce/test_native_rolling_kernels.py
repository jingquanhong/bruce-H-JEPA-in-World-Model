"""Keep all mesh vertices/contact/reset semantics when compiling odometry."""
import json,unittest
from pathlib import Path
import numpy as np
from scipy.spatial.transform import Rotation
from native_rolling_sensor_estimator import RollingSoleOdometry,CompiledRollingSoleOdometry,NativeRollingSensorEstimator


class RollingKernelChecks(unittest.TestCase):
    def test_ground_heading_alignment_preserves_gravity_and_floor_height(self):
        from types import SimpleNamespace
        path=Path(__file__).resolve().parents[3]/'output/bruce_observable_crossing_20261128/native_sole_geometry.json'
        vertices=json.loads(path.read_text())['vertices'];fk=[None]*34
        fk[8]=np.array([.074,-.07,-.44]);fk[25]=np.array([.074,.07,-.44]);fk[14]=fk[31]=np.eye(3)
        obj=NativeRollingSensorEstimator.__new__(NativeRollingSensorEstimator)
        R=Rotation.from_euler('zyx',[18.,2.,-1.],degrees=True).as_matrix()
        obj.R=R.copy();obj.last_fk=fk;obj.last_timestamp=1.;obj.last_native_velocity=np.zeros(10)
        obj.gyro=np.zeros(3);obj.last_sensor_packet={'imu_acceleration':R.T@np.array([0.,0.,9.81])}
        obj.switch_filter=SimpleNamespace(value=np.ones(4,dtype=bool))
        obj.odometry=RollingSoleOdometry(vertices)
        previous=obj.reset_ground_frame();position=obj.reset_ground_frame(align_heading=True)
        np.testing.assert_allclose(obj.R.T@np.array([0.,0.,1.]),R.T@np.array([0.,0.,1.]),atol=1e-14)
        self.assertAlmostEqual(float(np.arctan2(obj.R[1,0],obj.R[0,0])),0.,places=13)
        self.assertAlmostEqual(position[2],previous[2],places=13)

    def test_contact_changes_rolling_and_ground_reset_match_reference(self):
        path=Path(__file__).resolve().parents[3]/'output/bruce_observable_crossing_20261128/native_sole_geometry.json'
        vertices=json.loads(path.read_text())['vertices']
        a=RollingSoleOdometry(vertices);b=CompiledRollingSoleOdometry(vertices)
        rng=np.random.default_rng(27)
        for i in range(500):
            fk=[None]*34
            for k,off in enumerate((0,17)):
                fk[off+8]=np.array([.07,(-1 if k==0 else 1)*.07,-.42])+rng.normal(0,.003,3)
                fk[off+9]=rng.normal(0,.01,3)
                fk[off+14]=Rotation.from_rotvec(rng.normal(0,.04,3)).as_matrix()
                fk[off+15]=rng.normal(0,.1,(3,5))
            R=Rotation.from_rotvec(rng.normal(0,.03,3)).as_matrix()
            if i in (150,350):
                np.testing.assert_allclose(a.reset_ground_frame(fk,R),b.reset_ground_frame(fk,R),atol=1e-13)
            contact=np.array([(i//13)%2,(i//19)%2],dtype=bool)
            args=(fk,rng.normal(0,.05,10),R,rng.normal(0,.02,3),np.array([0.,0.,9.81])+rng.normal(0,.1,3),contact)
            ra=a.update(*args);rb=b.update(*args)
            np.testing.assert_allclose(ra,rb,rtol=1e-12,atol=1e-12)
            self.assertEqual(a.anchors.keys(),b.anchors.keys())
            for k in a.anchors:np.testing.assert_allclose(a.anchors[k],b.anchors[k],rtol=1e-12,atol=1e-12)


if __name__=='__main__':unittest.main()
