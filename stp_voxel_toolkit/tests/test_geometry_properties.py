"""Round-trip arbitrary voxel shapes via closed meshes and exported face IDs."""
import contextlib
import io
from pathlib import Path
import queue
import tempfile
import unittest

import numpy as np

from test_model_generation import TOOLKIT
import gui
import stp_to_voxel_vtk as cli
import stl_surface_to_vgm as surface
from vtk_selection_to_vgm import read_legacy_vtk, selected_voxels


def exposed_faces(grid):
    for cell in np.argwhere(grid):
        for axis in range(3):
            side = np.eye(3, dtype=int)[axis]
            for outward in (-1, 1):
                neighbor = cell + side * outward
                if np.all(neighbor >= 0) and np.all(neighbor < grid.shape) and grid[tuple(neighbor)]:
                    continue
                start = cell + side * (outward > 0)
                u, v = np.roll(side, 1), np.roll(side, 2)
                if outward < 0:
                    u, v = v, u
                yield tuple(cell), axis, outward, np.array([start, start + u, start + u + v, start + v])


class GeometryProperties(unittest.TestCase):
    def test_seeded_random_shapes_keep_voids_islands_and_thin_walls(self):
        rng = np.random.default_rng(20261202)
        for case in range(16):
            shape = tuple(rng.integers(2, 7, size=3))
            expected = rng.random(shape) < (0.1 + case / 20)
            expected[0, 0, 0] = True
            quads = [q for _, _, _, q in exposed_faces(expected)]
            triangles = np.array([q[ids] for q in quads for ids in ([0, 1, 2], [0, 2, 3])])
            origin = rng.integers(-1000, 1000, size=3)
            spacing = np.exp2(rng.integers(-4, 4, size=3).astype(float))
            mesh = (origin + spacing * triangles).transpose(0, 2, 1)
            bounds = np.array([origin, origin + spacing * shape])
            for backend in (cli.voxel, cli.pvoxel):
                with self.subTest(case=case, shape=shape, backend=backend.__name__), contextlib.redirect_stdout(io.StringIO()):
                    grid = backend.Voxel(*shape).VOXELISE(mesh, ray="xyz", bounds=bounds, parallel=False)
                    np.testing.assert_array_equal(grid, expected)

    def test_surface_ids_and_outward_geometry(self):
        rng = np.random.default_rng(45)
        origin = np.array([5., -10., 1.])
        spacing = np.array([2., 0.5, 4.])
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp) / "surface.vtk"
            for grid in (np.zeros((1, 1, 1)), np.ones((2, 3, 1)), rng.integers(0, 2, (4, 3, 5))):
                expected = {(cell, 2 * axis + int(sign > 0)): quad for cell, axis, sign, quad in exposed_faces(grid)}
                for api in (cli, gui):
                    with self.subTest(shape=grid.shape, api=api.__name__):
                        args = (queue.Queue(),) if api is gui else ()
                        faces, points = api.write_surface_vtk(path, grid, origin, spacing, *args)
                        self.assertEqual((faces, points), (len(expected), 4 * len(expected)))
                        data = read_legacy_vtk(path).cell_data
                        raw = path.read_bytes().split(f"POINTS {points} float\n".encode(), 1)[1]
                        quads = np.frombuffer(raw, dtype=">f4", count=points * 3).reshape(-1, 4, 3)
                        cells = np.column_stack([data["voxel_" + axis] for axis in "ijk"])
                        self.assertEqual(selected_voxels(path, grid.shape), {cell for cell, _ in expected})
                        for cell, face, eid, quad in zip(cells, data["face_id"], data["voxel_eid"], quads):
                            ref = origin + spacing * expected[tuple(cell), face]
                            self.assertEqual(set(map(tuple, quad)), set(map(tuple, ref)))
                            self.assertGreater(np.dot(np.cross(quad[1]-quad[0], quad[2]-quad[0]),
                                                      np.cross(ref[1]-ref[0], ref[2]-ref[0])), 0)
                            self.assertEqual(eid, np.ravel_multi_index(cell, grid.shape, order="F") + 1)

    def test_distance_on_face_edges_vertices_and_degenerate_segments(self):
        tri = np.array([[0., 0, 0], [2, 0, 0], [0, 2, 0]])
        points = np.array([[-1, -1, 0], [3, 0, 0], [0, 3, 0], [1, -2, 0], [-2, 1, 0],
                           [2, 2, 0], [0.5, 0.5, 3]])
        np.testing.assert_allclose(surface.point_triangle_distance_squared(points, tri), [2, 1, 1, 4, 4, 2, 9])
        for triangle in (tri[[0, 0, 1]], tri[[1, 0, 0]], tri[[0, 1, 0]], tri[[0, 0, 0]]):
            end = triangle[:, 0].max()
            closest = points.copy()
            closest[:, 0] = np.clip(points[:, 0], 0, end)
            closest[:, 1:] = 0
            with self.subTest(triangle=triangle.tolist()), np.errstate(all="raise"):
                np.testing.assert_allclose(surface.point_triangle_distance_squared(points, triangle),
                                           ((points - closest)**2).sum(axis=1))

    def test_parallel_surface_selection_and_candidate_limit(self):
        fixture = TOOLKIT / "tests/fixtures/tangent_hole.stl"
        grid = np.ones((12, 8, 3), dtype=bool)
        grid[::2, :, :] = False
        # Independent brute force over all centers, including those outside the STL bounds.
        centers = np.argwhere(grid) + 0.5
        close = np.zeros(len(centers), dtype=bool)
        for tri in surface.read_ascii_or_binary_stl(fixture):
            close |= surface.point_triangle_distance_squared(centers, tri) <= 0.6**2
        expected = set(map(tuple, np.argwhere(grid)[close]))
        for workers in (1, 3):
            progress = []
            found = surface.surface_stl_to_voxels(fixture, grid, (0, 0, 0), (1, 1, 1), 0.6,
                                                  workers=workers, chunk_size=3, progress=lambda *v: progress.append(v))
            self.assertEqual(found, expected)
            self.assertEqual(progress[-1][0], progress[-1][1])
            self.assertEqual(progress[-1][2], len(expected))
        with self.assertRaisesRegex(RuntimeError, "voxel candidates"):
            surface.surface_stl_to_voxels(fixture, grid, (0, 0, 0), (1, 1, 1), 0.6, max_candidates_per_tri=1)
