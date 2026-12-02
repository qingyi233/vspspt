"""Exercise both shipped backends through their mesh and file APIs."""
import base64
import contextlib
import io
from pathlib import Path
import struct
import tempfile
import unittest
from unittest.mock import patch
import xml.etree.ElementTree as ET

import numpy as np

from test_model_generation import cube_mesh
from stp_to_voxel_vtk import pvoxel, voxel, write_ascii_stl


class RuntimeTests(unittest.TestCase):
    def setUp(self):
        temp = tempfile.TemporaryDirectory()
        self.addCleanup(temp.cleanup)
        self.root = Path(temp.name)
        self.mesh = cube_mesh()
        self.bounds = np.array([[1., 2., 3.], [5., 6., 7.]])

    def test_optional_constructor_and_resize(self):
        for backend in (pvoxel, voxel):
            with self.subTest(backend=backend.__name__):
                obj = backend.Voxel()
                obj.initSize(3, 4, 5)
                self.assertEqual((obj.Nx, obj.Ny, obj.Nz), (3, 4, 5))

    def test_binary_stl_accepts_arbitrary_header_bytes(self):
        path = self.root / "box.stl"
        triangles = self.mesh.transpose(0, 2, 1)
        with path.open("wb") as f:
            f.write(b"solid\xff".ljust(80, b"x") + struct.pack("<I", len(triangles)))
            for tri in triangles:
                f.write(struct.pack("<12fH", 0, 0, 1, *tri.ravel(), 0))
        for backend in (pvoxel, voxel):
            with self.subTest(backend=backend.__name__):
                self.assertEqual(backend.stlGetFormat(str(path)), "binary")
                np.testing.assert_equal(backend.Read_stl(str(path))[0], self.mesh)
                grid = backend.Voxel(3, 3, 3).VOXELISE(str(path), parallel=False)
                self.assertTrue(grid.all())

    def test_ascii_file_retains_submillimeter_features_far_from_origin(self):
        path = self.root / "fine.stl"
        mesh = self.mesh / 1024 + 2**21
        write_ascii_stl(path, "fine", mesh.transpose(0, 2, 1).reshape(-1, 3))
        for backend in (voxel, pvoxel):
            with self.subTest(backend=backend.__name__):
                self.assertEqual(backend.stlGetFormat(str(path)), "ascii")
                np.testing.assert_array_equal(backend.Read_stl(str(path))[0], mesh)

    def test_single_axis_mesh_has_correct_world_nodes_and_hexahedra(self):
        for ray in ("z", "xyz"):
            for backend in (pvoxel, voxel):
                with self.subTest(backend=backend.__name__, ray=ray), contextlib.redirect_stdout(io.StringIO()):
                    obj = backend.Voxel(4, 4, 4)
                    obj.VOXELISE(self.mesh, ray=ray, bounds=self.bounds, parallel=False)
                    self.assertEqual(obj.voxelgrid.sum(), 8)
                    obj.gen_vox_info()
                    self.assertEqual((obj.nele, obj.nnod), (8, 27))
                    np.testing.assert_array_equal(obj.nod_coor_abs, self.bounds[0] + obj.nod_coor)
                    cells = obj.nod_coor[obj.ele_nod]
                    self.assertEqual(cells.shape, (8, 8, 3))
                    for cell in cells:
                        self.assertEqual(len(np.unique(cell, axis=0)), 8)
                        np.testing.assert_equal(np.ptp(cell, axis=0), [1, 1, 1])

    def test_exported_mesh_connectivity_and_vtu_payload_sizes(self):
        for backend in (pvoxel, voxel):
            with self.subTest(backend=backend.__name__), contextlib.redirect_stdout(io.StringIO()):
                obj = backend.Voxel(2, 2, 2)
                obj.VOXELISE(self.mesh, parallel=False)
                obj.gen_vox_info()
                for ext in ("inp", "vtk", "vtu"):
                    obj.save_mesh(str(self.root / ("box." + ext)))
                self.assertIn("*Element, type=C3D8R", (self.root / "box.inp").read_text())
                self.assertIn("CELL_TYPES", (self.root / "box.vtk").read_text())
                arrays = ET.parse(self.root / "box.vtu").findall(".//DataArray")
                expected = {"Points": obj.nod_coor_abs.ravel(), "connectivity": obj.ele_nod.ravel(),
                            "offsets": 8 * np.arange(1, obj.nele + 1), "types": np.full(obj.nele, 12)}
                self.assertEqual({a.get("Name") for a in arrays}, set(expected))
                for a in arrays:
                    raw = base64.b64decode(a.text.strip(), validate=True)
                    self.assertEqual(int.from_bytes(raw[:4], "little"), len(raw) - 4)
                    key = a.get("Name")
                    values = np.frombuffer(raw[4:], "<f4" if key == "Points" else "<i4")
                    np.testing.assert_allclose(values, expected[key], rtol=1e-6)

    def test_invalid_ray_rejected_before_sampling(self):
        for backend in (voxel, pvoxel):
            for ray in ("", "q", "xx", "xyzz"):
                with self.subTest(backend=backend.__name__, ray=ray), self.assertRaises(ValueError):
                    backend.Voxel(2, 2, 2).VOXELISE(self.mesh, ray=ray, parallel=False)


    def test_parallel_on_single_cpu(self):
        with patch.object(pvoxel, "NUM_CORES", 1):
            grid = pvoxel.Voxel(4, 4, 4).VOXELISE(self.mesh, ray="xyz", bounds=self.bounds, parallel=True)
        expected = np.zeros((4, 4, 4), bool)
        expected[1:3, 1:3, 1:3] = True
        np.testing.assert_equal(grid, expected)

    def test_single_cell_and_anisotropic_sampling(self):
        for dims in ((1, 1, 1), (1, 3, 7), (8, 1, 2)):
            for backend in (pvoxel, voxel):
                for explicit in (False, True):
                    with self.subTest(dims=dims, backend=backend.__name__, explicit=explicit):
                        obj = backend.Voxel(*dims)
                        bounds = np.stack((self.mesh.min(axis=(0, 2)), self.mesh.max(axis=(0, 2))))
                        grid = obj.VOXELISE(self.mesh, bounds=bounds if explicit else None, parallel=False)
                        self.assertEqual(grid.shape, dims)
                        self.assertTrue(grid.all())
                        for i, axis in enumerate((obj.gridCOx, obj.gridCOy, obj.gridCOz)):
                            step = 2 / (dims[i] + (0 if explicit else 0.5))
                            np.testing.assert_allclose(axis, bounds[0, i] + (np.arange(dims[i]) + 0.5) * step)

    def test_invalid_grid_dimensions_and_bounds(self):
        for backend in (pvoxel, voxel):
            with self.subTest(backend=backend.__name__), self.assertRaises(ValueError):
                backend.Voxel(1, 0, 2).VOXELISE(self.mesh)
            for box in ([0, 1], [[1, 2, 3], [2, 4, 5]], [[0, 0, 0], [8, 9, np.inf]]):
                with self.subTest(backend=backend.__name__, bounds=box), self.assertRaises(ValueError):
                    backend.Voxel(2, 2, 2).VOXELISE(self.mesh, bounds=box)

    def test_missing_export_directory_raises(self):
        for backend in (voxel, pvoxel):
            obj = backend.Voxel(2, 2, 2)
            obj.VOXELISE(self.mesh, parallel=False)
            obj.gen_vox_info()
            for ext in ("inp", "vtk", "vtu"):
                with self.subTest(backend=backend.__name__, ext=ext), self.assertRaises((RuntimeError, OSError)):
                    obj.save_mesh(str(self.root / "missing" / ("mesh." + ext)))


    def test_malformed_ascii_triangle_is_rejected(self):
        path = self.root / "broken.stl"
        for payload in ("vertex 0 0 bad", "vertex 0 0 0\nvertex 1 1 1"):
            path.write_text("solid abc\nfacet normal 0 0 1\nvertex 1 0 0\nvertex 0 1 0\n" +
                            payload + "\nendfacet\nendsolid abc\n", encoding="ascii")
            for backend in (voxel, pvoxel):
                with self.subTest(payload=payload, backend=backend.__name__), self.assertRaises(ValueError):
                    backend.Read_stl(str(path))

    def test_named_solid_and_unicode_export_path(self):
        path = self.root / "几何.stl"
        write_ascii_stl(path, "vertex fixture", self.mesh.transpose(0, 2, 1).reshape(-1, 3))
        for backend in (voxel, pvoxel):
            with self.subTest(backend=backend.__name__):
                vertices, _, name = backend.Read_stl(str(path))
                self.assertEqual(name, "vertex fixture")
                np.testing.assert_array_equal(vertices, self.mesh)
                obj = backend.Voxel(2, 2, 2)
                obj.VOXELISE(vertices, parallel=False)
                obj.gen_vox_info()
                out = self.root / f"{backend.__name__}体素.vtu"
                obj.save_mesh(str(out))
                self.assertEqual(ET.parse(out).find(".//Piece").get("NumberOfCells"), "8")

    def test_ambiguous_rays_recover_from_adjacent_solid_columns(self):
        # An extra small internal facet gives exactly one Z ray a third hit.
        internal = np.array([[[2.6, 3.6, 5.], [2.9, 3.6, 5.], [2.75, 3.9, 5.]]]).transpose(0, 2, 1)
        mesh = np.concatenate((self.mesh, internal))
        bounds = self.mesh.min(axis=(0, 2)), self.mesh.max(axis=(0, 2))
        for backend in (voxel, pvoxel):
            for parallel in (False, True):
                with self.subTest(backend=backend.__name__, parallel=parallel), patch.object(pvoxel, "NUM_CORES", 4):
                    actual = backend.Voxel(4, 4, 4).VOXELISE(mesh, ray="z", bounds=bounds, parallel=parallel)
                    np.testing.assert_equal(actual.reshape(4, 4, 4), np.ones((4, 4, 4)))

    def test_invalid_mesh_shape_nonfinite_or_flat(self):
        flat = self.mesh.copy()
        flat[:, 2, :] = 4
        for backend in (pvoxel, voxel):
            for bad in (np.empty((0, 3, 3)), np.zeros((3, 2)), np.full((2, 3, 3), np.nan), flat):
                with self.subTest(backend=backend.__name__, shape=bad.shape), self.assertRaises(ValueError):
                    backend.Voxel(2, 2, 2).VOXELISE(bad, parallel=False)

    def test_empty_grid_exports_zero_cells(self):
        # No center in a 2x2x2 grid over this padded box lies inside the cube.
        bounds = np.array([[-100., -100., -100.], [100., 100., 100.]])
        for backend in (voxel, pvoxel):
            with self.subTest(backend=backend.__name__):
                obj = backend.Voxel(2, 2, 2)
                self.assertFalse(obj.VOXELISE(self.mesh, bounds=bounds, parallel=False).any())
                obj.gen_vox_info()
                self.assertEqual((obj.nele, obj.nnod), (0, 0))
                path = self.root / "empty.vtu"
                obj.save_mesh(str(path))
                for a in ET.parse(path).findall(".//DataArray"):
                    self.assertEqual(base64.b64decode(a.text.strip(), validate=True), bytes(4))
