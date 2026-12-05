import unittest
import numpy as np
from scipy.spatial.transform import Rotation
from observed_body_geometry import obb_column_overlap, ObservedBodyGeometry


class BodyGeometryChecks(unittest.TestCase):
    def test_sat_eliminates_diagonal_aabb_false_overlap(self):
        rotation = Rotation.from_euler('z', 45, degrees=True).as_matrix()
        center = np.zeros(3)
        half = np.array([1., .05, .05])
        columns = np.array([[.5, -.5, 0.], [.5, .5, 0.]])
        halves = np.full((2, 3), .02)
        # Both pass the world AABB check, but only the second touches the OBB.
        self.assertTrue((abs(columns) <= abs(rotation) @ half + halves).all())
        np.testing.assert_array_equal(obb_column_overlap(center, rotation, half, columns, halves), [False, True])

    def test_touching_and_separated_boxes(self):
        result = obb_column_overlap(np.zeros(3), np.eye(3), np.ones(3),
                                    np.array([[2., 0., 0.], [2.001, 0., 0.]]), np.ones((2, 3)))
        np.testing.assert_array_equal(result, [True, False])

    def test_urdf_transforms_match_mujoco_forward_kinematics(self):
        import mujoco
        from pathlib import Path
        root = Path(__file__).resolve().parents[3]
        scene = root / 'output/bruce_hjepa_thesis_20261204/crossing_clearance_development_v1/box_h04_s27004/obstacle_assets/free_base_scene.xml'
        model = mujoco.MjModel.from_xml_path(str(scene))
        data = mujoco.MjData(model)
        body = ObservedBodyGeometry()
        p = np.zeros((1, 35))
        p[0, :10] = np.array([.2, -.3, .1, .4, -.2, -.2, .25, -.1, .3, -.1])
        q = Rotation.from_euler('xyz', [.03, -.04, .05]).as_quat()
        p[0, 20:24] = np.r_[q[3], q[:3]]
        p[0, 32:35] = [.02, -.01, .42]
        data.qpos[:7] = np.r_[p[0, 32:35], p[0, 20:24]]
        names = [j[5] for j in body.robot.joints if j[5] is not None]
        self.assertEqual(set(names), set(range(10)))
        for joint in body.robot.joints:
            parent, child, xyz, fixed, axis, index = joint
            if index is None:
                continue
            joint_id = next(i for i in range(model.njnt) if model.jnt_bodyid[i] == mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_BODY, child))
            data.qpos[model.jnt_qposadr[joint_id]] = p[0, index]
        mujoco.mj_forward(model, data)
        for name, (rotation, position) in body.transforms(p).items():
            i = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_BODY, name)
            # Saved MuJoCo XML rounds imported quaternions to six digits.
            np.testing.assert_allclose(position[0], data.xpos[i], atol=1e-6)
            np.testing.assert_allclose(rotation[0], data.xmat[i].reshape(3, 3), atol=3e-6)


if __name__ == '__main__':
    unittest.main()
