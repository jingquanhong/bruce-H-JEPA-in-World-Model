"""CAD convex link/depth-column SAT, refining conservative link OBB flags."""
import xml.etree.ElementTree as ET
import numpy as np
from scipy.spatial import ConvexHull
from scipy.spatial.transform import Rotation
from observed_body_geometry import ObservedBodyGeometry


def convex_column_overlap(vertices, normals, edges, centers, halves):
    """Convex polytope/AABB separating axes; pure geometry, no dynamics."""
    axes = np.concatenate((np.eye(3), normals,
        np.cross(edges[:, None, :], np.eye(3)[None, :, :]).reshape(-1, 3)))
    lengths = np.linalg.norm(axes, axis=-1)
    axes = axes[lengths > 1e-9] / lengths[lengths > 1e-9, None]
    projection = np.asarray(vertices) @ axes.T
    middle = np.asarray(centers) @ axes.T
    radius = np.asarray(halves) @ abs(axes).T
    return np.all((middle + radius >= projection.min(0) - 1e-9) &
                  (middle - radius <= projection.max(0) + 1e-9), axis=-1)


def unique_directions(value):
    value = np.asarray(value)
    lengths = np.linalg.norm(value, axis=1)
    value = value[lengths > 1e-9] / lengths[lengths > 1e-9, None]
    sign_index = np.argmax(abs(value), axis=1)
    value *= np.sign(value[np.arange(len(value)), sign_index])[:, None]
    _, index = np.unique(np.round(value, 7), axis=0, return_index=True)
    return value[index]


class ObservedConvexBodyGeometry(ObservedBodyGeometry):
    def __init__(self, urdf=None):
        import trimesh
        super().__init__(urdf)
        self.hulls = {}
        for link in ET.parse(self.urdf).getroot().findall('link'):
            vertices = []
            for collision in link.findall('collision'):
                spec = collision.find('geometry/mesh')
                if spec is None:
                    continue
                mesh = trimesh.load(self.urdf.parent / spec.get('filename'))
                v = np.asarray(mesh.vertices) * np.fromstring(spec.get('scale', '1 1 1'), sep=' ')
                origin = collision.find('origin')
                if origin is not None:
                    v = v @ Rotation.from_euler('xyz', np.fromstring(origin.get('rpy', '0 0 0'), sep=' ')).as_matrix().T
                    v += np.fromstring(origin.get('xyz', '0 0 0'), sep=' ')
                vertices.append(v)
            if not vertices:
                continue
            v = np.concatenate(vertices)
            hull = ConvexHull(v)
            triangles = v[hull.simplices]
            edges = unique_directions((np.roll(triangles, -1, axis=1) - triangles).reshape(-1, 3))
            self.hulls[link.get('name')] = (v[hull.vertices], unique_directions(hull.equations[:, :3]), edges)

    def risk(self, proprio, height_map, clearance=.003):
        coarse = super().risk(proprio, height_map, clearance)
        transforms = self.transforms(proprio)
        height = np.asarray(height_map.height)
        cells = np.argwhere(height > .008)
        top = height[tuple(cells.T)] + clearance
        centers = np.c_[np.asarray(height_map.origin) + (cells + .5) * height_map.resolution, top / 2]
        halves = np.c_[np.full((len(cells), 2), height_map.resolution / 2), top / 2]
        flags = coarse['conservative_overlap'].copy()
        for i, name in enumerate(self.links):
            vertices, normals, edges = self.hulls[name]
            rotations, positions = transforms[name]
            for tick in np.flatnonzero(flags[:, i]):
                rotation, position = rotations[tick], positions[tick]
                world = vertices @ rotation.T + position
                lower, upper = world.min(0), world.max(0)
                broad = ((centers + halves >= lower) & (centers - halves <= upper)).all(-1)
                if not broad.any() or not convex_column_overlap(world, normals @ rotation.T, edges @ rotation.T,
                                                                centers[broad], halves[broad]).any():
                    flags[tick, i] = False
        coarse['obb_broad_flags'] = coarse['conservative_overlap']
        coarse['conservative_overlap'] = flags
        coarse['penetration_upper_bound_m'] *= flags
        coarse['geometry'] = 'URDF CAD convex hulls vs observed depth columns; full separating-axis test after OBB broad phase'
        return coarse
