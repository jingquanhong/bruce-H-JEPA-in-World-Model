import unittest
import numpy as np
from scipy.spatial import ConvexHull
from scipy.spatial.transform import Rotation
from observed_convex_body_geometry import convex_column_overlap, unique_directions


class ConvexGeometryChecks(unittest.TestCase):
    def test_tetrahedron_excludes_empty_corner_of_its_box(self):
        v = np.array([[0., 0., 0.], [1., 0., 0.], [0., 1., 0.], [0., 0., 1.]])
        hull = ConvexHull(v)
        triangle = v[hull.simplices]
        edges = unique_directions((np.roll(triangle, -1, axis=1) - triangle).reshape(-1, 3))
        centers = np.array([[.8, .8, .8], [.2, .2, .2]])
        half = np.full((2, 3), .01)
        np.testing.assert_array_equal(convex_column_overlap(v, hull.equations[:, :3], edges, centers, half), [False, True])

    def test_rotated_convex_collision_and_separation(self):
        v = np.array([[x, y, z] for x in (-1., 1.) for y in (-.05, .05) for z in (-.05, .05)])
        rotation = Rotation.from_euler('z', 45, degrees=True).as_matrix()
        hull = ConvexHull(v)
        triangles = v[hull.simplices]
        edges = unique_directions((np.roll(triangles, -1, axis=1) - triangles).reshape(-1, 3))
        result = convex_column_overlap(v @ rotation.T, hull.equations[:, :3] @ rotation.T, edges @ rotation.T,
                                       np.array([[.5, -.5, 0.], [.5, .5, 0.]]), np.full((2, 3), .02))
        np.testing.assert_array_equal(result, [False, True])


if __name__ == '__main__':
    unittest.main()
