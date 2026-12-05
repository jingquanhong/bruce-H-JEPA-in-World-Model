"""Regression against splitting the URDF sole along its thickness axis."""
import json
from pathlib import Path
import unittest
import numpy as np
from scipy.spatial.transform import Rotation
from native_sim_sensors import sole_contact_switches

ROOT=Path(__file__).resolve().parents[3]


class FootSwitchFrameTests(unittest.TestCase):
    def test_real_mesh_flat_and_pitched_in_both_link_frames(self):
        geometry=json.loads((ROOT/'output/bruce_observable_crossing_20261128/native_sole_geometry.json').read_text())
        for native,transform in zip(geometry['vertices'],geometry['urdf_to_native_foot_rotations']):
            native=np.asarray(native);transform=np.asarray(transform)
            link=native@transform
            for pitch,expected in [(0.,[True,True]),(.1,[True,False]),(-.1,[False,True])]:
                world=native@Rotation.from_euler('y',pitch).as_matrix().T
                with self.subTest(pitch=pitch):
                    self.assertEqual(sole_contact_switches(link,world,True,transform),expected)
                    self.assertEqual(sole_contact_switches(link,world,False,transform),[False,False])

    def test_switch_identity_survives_a_rotated_urdf_link_frame(self):
        native=np.array([[.05,-.01,-.025],[.05,.01,-.025],[-.035,-.01,-.025],[-.035,.01,-.025]])
        for angles in [[0,0,0],[.3,-.7,1.2],[-1.2,.8,.4]]:
            transform=Rotation.from_euler('xyz',angles).as_matrix()
            link=native@transform
            for pitch,expected in [(0.,[True,True]),(.1,[True,False]),(-.1,[False,True])]:
                world=native@Rotation.from_euler('y',pitch).as_matrix().T+np.array([.2,.1,.025])
                self.assertEqual(sole_contact_switches(link,world,True,transform),expected)


if __name__=='__main__':unittest.main()
