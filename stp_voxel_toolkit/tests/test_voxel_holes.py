"""Regression for paired tangent contacts inside a closed through-hole."""

import contextlib
import io
from pathlib import Path
import subprocess
import sys
import tempfile
import unittest
from unittest.mock import patch

import numpy as np

TOOLKIT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(TOOLKIT))
from stp_to_voxel_vtk import pvoxel, voxel
from vtk_selection_to_vgm import read_occupancy


def perforated_plate():
    # On y=4.5 an X ray touches the two teeth of the hole roof at x=3,7.
    outer = [(0, 0), (10, 0), (10, 7), (7, 7), (5, 7), (3, 7), (0, 7)]
    inner = [(1, 1), (9, 1), (9, 6), (7, 4.5), (5, 6), (3, 4.5), (1, 6)]
    triangles = []
    for i in range(len(inner)):
        j = (i + 1) % len(inner)
        a, b, c, d = outer[i], outer[j], inner[j], inner[i]
        for p, q, r, s in [
            [(*a, 0), (*d, 0), (*c, 0), (*b, 0)],
            [(*a, 1), (*b, 1), (*c, 1), (*d, 1)],
            [(*a, 0), (*b, 0), (*b, 1), (*a, 1)],
            [(*d, 0), (*d, 1), (*c, 1), (*c, 0)],
        ]:
            triangles.extend(((p, q, r), (p, r, s)))
    return np.array(triangles, dtype=float).transpose(0, 2, 1)


def reference_mask(scale=1):
    shape = (10 * scale, 7 * scale, scale)
    x, y, _ = (np.indices(shape) + 0.5) / scale
    roof = np.interp(x, [1, 3, 5, 7, 9], [6, 4.5, 6, 4.5, 6])
    return ~((1 < x) & (x < 9) & (1 < y) & (y < roof))


class HoleTests(unittest.TestCase):
    def check_grid(self, backend, parallel, ray, mesh, expected):
        bounds = np.stack((mesh.min(axis=(0, 2)), mesh.max(axis=(0, 2))))
        with contextlib.redirect_stdout(io.StringIO()):
            grid = backend.Voxel(*expected.shape).VOXELISE(mesh, ray=ray, parallel=parallel, bounds=bounds)
        np.testing.assert_array_equal(np.asarray(grid).reshape(expected.shape), expected)

    def test_two_tangencies_do_not_bridge_the_hole(self):
        for backend, parallel in ((voxel, False), (voxel, True), (pvoxel, False)):
            for ray in ("xyz", "x", "y", "z", "xy"):
                with self.subTest(backend=backend.__name__, parallel=parallel, ray=ray):
                    self.check_grid(backend, parallel, ray, perforated_plate(), reference_mask())

    def test_rotated_translated_plate_and_reversed_facets(self):
        mesh = perforated_plate()[::-1, [2, 0, 1], :].copy()
        mesh[::2] = mesh[::2, :, ::-1]
        mesh += np.array([2**19, -2**22, 2**28])[None, :, None]
        for scale in (1, 3):
            expected = reference_mask(scale).transpose(2, 0, 1)
            for backend in (voxel, pvoxel):
                with self.subTest(backend=backend.__name__, scale=scale):
                    self.check_grid(backend, False, "y", mesh, expected)

    def test_python_worker_path(self):
        with patch.object(pvoxel, "NUM_CORES", 4):
            self.check_grid(pvoxel, True, "x", perforated_plate(), reference_mask())

    def test_xyz_requires_two_direction_votes(self):
        # Put some centers on the boundary so the directional masks disagree.
        shape = (11, 8, 2)
        bounds = np.array([[-0.5, -0.5, -0.5], [10.5, 7.5, 1.5]])
        for backend in (voxel, pvoxel):
            with self.subTest(backend=backend.__name__), contextlib.redirect_stdout(io.StringIO()):
                masks = {}
                for ray in ("x", "y", "z", "xyz"):
                    grid = backend.Voxel(*shape).VOXELISE(perforated_plate(), ray=ray, parallel=False, bounds=bounds)
                    masks[ray] = np.asarray(grid, dtype=int).reshape(shape)
                votes = masks["x"] + masks["y"] + masks["z"]
                self.assertTrue(np.any(votes == 1))
                self.assertTrue(np.any(votes == 2))
                np.testing.assert_array_equal(masks["xyz"], votes >= 2)

    def test_stl_cli_exports_open_hole(self):
        fixture = Path(__file__).parent / "fixtures" / "tangent_hole.stl"
        # The CLI uses at least two cells on the shortest axis.
        expected = reference_mask().repeat(2, axis=2)
        for options in ([], ["--python"]):
            with self.subTest(options=options), tempfile.TemporaryDirectory() as directory:
                result = subprocess.run(
                    [sys.executable, str(TOOLKIT / "stp_to_voxel_vtk.py"), "--input", str(fixture),
                     "--output", directory, "--resolution", "10", *options], capture_output=True, text=True)
                self.assertEqual(result.returncode, 0, result.stderr)
                grid, origin, spacing = read_occupancy(next(Path(directory).glob("*_occupancy_*.vtk")))
                np.testing.assert_array_equal(grid, expected)
                np.testing.assert_allclose(origin, [0, 0, 0])
                np.testing.assert_allclose(spacing, [1, 1, 0.5])

    def test_step_round_bore_is_open_through_every_layer(self):
        import gmsh

        with tempfile.TemporaryDirectory() as directory:
            step = Path(directory) / "round_bore.step"
            gmsh.initialize(interruptible=False)
            try:
                gmsh.option.setNumber("General.Terminal", 0)
                gmsh.model.add("round_bore")
                occ = gmsh.model.occ
                block = occ.addBox(0, 0, 0, 10, 10, 2)
                bore = occ.addCylinder(5, 5, -1, 0, 0, 4, 2)
                occ.cut([(3, block)], [(3, bore)])
                occ.synchronize()
                gmsh.write(str(step))
            finally:
                gmsh.finalize()

            result = subprocess.run(
                [sys.executable, str(TOOLKIT / "stp_to_voxel_vtk.py"), "--input", str(step),
                 "--output", directory, "--resolution", "20", "--mesh-size", "0.5"],
                capture_output=True, text=True)
            self.assertEqual(result.returncode, 0, result.stderr)
            grid, _, _ = read_occupancy(next(step.parent.glob("*_occupancy_*.vtk")))
            self.assertEqual(grid.shape, (20, 20, 4))
            x, y, _ = (np.indices(grid.shape) + 0.5) * 0.5
            radius = np.hypot(x - 5, y - 5)
            # Allow for the polygonal approximation only near the curved wall.
            self.assertFalse(grid[radius < 1.9].any())
            self.assertTrue(grid[radius > 2.1].all())


if __name__ == "__main__":
    unittest.main()
