"""URDF link-volume risk against causal depth columns, without scene truth.

Local CAD bounding boxes are conservative, not exact contact surfaces. The
oriented-box SAT reduces axis-aligned broad-phase false positives; it cannot
remove CAD-box, depth raster or state-estimation uncertainty.
"""

from tools.project_paths import relocate as relocate_recorded_paths
import json
from pathlib import Path
import numpy as np
from scipy.spatial.transform import Rotation
from depth_robot_mask import RobotSelfMask


def obb_column_overlap(center, rotation, half, centers, halves):
    """15-axis SAT for one oriented link box and many world-axis columns."""
    axes = np.concatenate((rotation.T, np.eye(3),
        np.cross(rotation.T[:, None, :], np.eye(3)[None, :, :]).reshape(9, 3)))
    separation = np.abs((np.asarray(centers) - center) @ axes.T)
    link_radius = np.abs(axes @ rotation) @ half
    column_radius = np.asarray(halves) @ np.abs(axes).T
    return np.all(separation <= link_radius + column_radius + 1e-10, axis=-1)


class ObservedBodyGeometry:
    def __init__(self, urdf=None):
        asset = relocate_recorded_paths(json.loads((Path(__file__).parent / 'assets/hjepa_urdf_foot_geometry.json').read_text()))
        names = [joint['name'] for chain in asset['chains'] for joint in chain]
        self.urdf = Path(urdf or asset['urdf'])
        self.robot = RobotSelfMask(self.urdf, names, padding=0.)
        self.links = list(self.robot.bounds)

    def transforms(self, proprio):
        p = np.asarray(proprio, dtype=float)
        if p.ndim != 2 or p.shape[1] != 35 or not np.isfinite(p).all():
            raise ValueError('Expected finite time-major observed35, never simulator poses')
        norm = np.linalg.norm(p[:, 20:24], axis=-1)
        if np.any(norm < .25):
            raise ValueError('Unusable quaternion')
        q = p[:, 20:24] / norm[:, None]
        transforms = {self.robot.root: (Rotation.from_quat(np.c_[q[:, 1:], q[:, 0]]).as_matrix(), p[:, 32:35])}
        remaining = self.robot.joints.copy()
        while remaining:
            changed = False
            for joint in remaining[:]:
                parent, child, xyz, fixed, axis, index = joint
                if parent not in transforms:
                    continue
                rotation, position = transforms[parent]
                child_position = position + np.einsum('nij,j->ni', rotation, xyz)
                child_rotation = rotation @ fixed
                if index is not None:
                    child_rotation = child_rotation @ Rotation.from_rotvec(p[:, index, None] * axis).as_matrix()
                transforms[child] = child_rotation, child_position
                remaining.remove(joint)
                changed = True
            if not changed:
                raise ValueError('Disconnected robot kinematics')
        return transforms

    def risk(self, proprio, height_map, clearance=.003):
        if not 0. <= clearance <= .01:
            raise ValueError('Declare a bounded geometry margin')
        transforms = self.transforms(proprio)
        height = np.asarray(height_map.height)
        cells = np.argwhere(height > .008)
        xy = np.asarray(height_map.origin) + (cells + .5) * height_map.resolution
        top = height[tuple(cells.T)] + clearance
        centers = np.c_[xy, top / 2]
        halves = np.c_[np.full((len(cells), 2), height_map.resolution / 2), top / 2]
        flags = np.zeros((len(proprio), len(self.links)), dtype=bool)
        penetration = np.zeros_like(flags, dtype=float)
        for link_index, name in enumerate(self.links):
            lower, upper = self.robot.bounds[name]
            local_center = (lower + upper) / 2
            half = (upper - lower) / 2
            rotations, positions = transforms[name]
            positions = positions + np.einsum('nij,j->ni', rotations, local_center)
            extent = np.einsum('nij,j->ni', np.abs(rotations), half)
            for i, (center, rotation, world_half) in enumerate(zip(positions, rotations, extent)):
                broad = (np.abs(centers - center) <= halves + world_half + 1e-10).all(-1)
                if not broad.any():
                    continue
                selected = np.flatnonzero(broad)
                overlap = obb_column_overlap(center, rotation, half, centers[selected], halves[selected])
                if not overlap.any():
                    continue
                flags[i, link_index] = True
                penetration[i, link_index] = max(0., float(top[selected[overlap]].max() - (center[2] - world_half[2])))
        return dict(links=self.links, conservative_overlap=flags, penetration_upper_bound_m=penetration,
                    risk_is_contact_label=False, uses_simulator_truth=False,
                    geometry='URDF link CAD oriented bounding boxes vs observed depth columns; conservative risk only')
