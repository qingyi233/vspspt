"""Verify file metadata, selection indices, and rejection of incomplete input."""
import argparse
from pathlib import Path
import struct
import tempfile
import unittest

import numpy as np

from test_model_generation import TOOLKIT
import non_design_to_vgm as region
import stl_surface_to_vgm as surface
import stp_to_voxel_vtk as cli
import vgm_stats
import voxel_grid
import vtk_selection_to_vgm as vtk


class FileContracts(unittest.TestCase):
    def setUp(self):
        temp = tempfile.TemporaryDirectory()
        self.addCleanup(temp.cleanup)
        self.path = Path(temp.name) / "input.vtk"
        self.header = b"# vtk DataFile Version 3.0\nfixture\n"

    def test_ascii_and_binary_field_arrays(self):
        for binary in (False, True):
            def payload(numbers, code):
                if binary:
                    return struct.pack(">" + str(len(numbers)) + code, *numbers) + b"\r\n"
                return (" ".join(map(str, numbers)) + "\r\n").encode()
            self.path.write_bytes(self.header + (b"BINARY" if binary else b"ASCII") +
                b"\nDATASET UNSTRUCTURED_GRID\nPOINTS 1 float\n" + payload([1, 2, 3], "f") +
                b"CELLS 1 2\n" + payload([1, 0], "i") + b"CELL_TYPES 1\n" + payload([1], "i") +
                b"POINT_DATA 1\nSCALARS unused float 3\nLOOKUP_TABLE default\n" + payload([1, 2, 3], "f") +
                b"CELL_DATA 1\nFIELD selections 2\nvoxel_eid 1 1 int\n" + payload([12], "i") +
                b"vector 2 1 double\n" + payload([3.5, -7.5], "d"))
            result = vtk.read_legacy_vtk(self.path)
            self.assertEqual((result.binary, result.point_count, result.cell_count), (binary, 1, 1))
            np.testing.assert_array_equal(result.cell_data["vector"], [[3.5, -7.5]])
            self.assertNotIn("unused", result.cell_data)
            self.assertEqual(vtk.selected_voxels(self.path, (2, 3, 4)), {(1, 2, 1)})

    def test_malformed_vtk_has_actionable_failure(self):
        for raw, message in [
            (b"garbage", "legacy VTK"),
            (self.header + b"XML\n", "mode"),
            (self.header + b"ASCII\nSCALARS x\n", "Malformed SCALARS"),
            (self.header + b"ASCII\nSCALARS x int\nEND\n", "LOOKUP_TABLE"),
            (self.header + b"ASCII\nFIELD x 1\ninvalid\n", "FIELD metadata"),
            (self.header + b"ASCII\nCELL_DATA 2\nSCALARS x int\nLOOKUP_TABLE default\n3", "2 ASCII values"),
            (self.header + b"BINARY\nCELL_DATA 2\nSCALARS x int\nLOOKUP_TABLE default\n123", "8 bytes"),
            (self.header + b"ASCII\nSCALARS x unknown\nLOOKUP_TABLE default\n", "Unsupported VTK data type"),
        ]:
            with self.subTest(message=message), self.assertRaisesRegex(ValueError, message):
                self.path.write_bytes(raw)
                vtk.read_legacy_vtk(self.path)

    def test_missing_occupancy_geometry_scalars_and_selection_ids(self):
        geometry = b"DIMENSIONS 3 3 3\nORIGIN 0 0 0\nSPACING 1 1 1\n"
        for content, message in [(b"", "DIMENSIONS"), (geometry, "scalar named"),
            (geometry + b"CELL_DATA 1\nSCALARS occupancy int\nLOOKUP_TABLE default\n1", "size mismatch")]:
            self.path.write_bytes(self.header + b"ASCII\n" + content)
            with self.assertRaisesRegex(ValueError, message):
                vtk.read_occupancy(self.path)
        for name, message in [("vtkOriginalCellIds", "Regenerate"), ("other", "Available")]:
            self.path.write_bytes(self.header + f"ASCII\nCELL_DATA 1\nSCALARS {name} int\nLOOKUP_TABLE default\n0".encode())
            with self.assertRaisesRegex(ValueError, message):
                vtk.selected_voxels(self.path, (3, 2, 2))

    def test_box_and_statistics_validation(self):
        for bad in (np.empty((0, 3, 3)), np.zeros((5, 3)), np.full((1, 3, 3), np.inf)):
            with self.assertRaises(ValueError):
                voxel_grid.mesh_bounds(bad)
        for origin, span in [((0, 0), (1, 1, 1)), ((1e20, 0, 0), (1, 1, 1))]:
            with self.assertRaises(ValueError):
                voxel_grid.validate_box(origin, span)
        for shape in ((2, 2), (2, 2, 0)):
            with self.assertRaises(ValueError):
                vgm_stats.mesh_statistics(np.zeros(shape), (1, 1, 1), (0, 0, 0), (1, 1, 1))

    def test_fixed_width_cards_round_trip(self):
        self.assertEqual(vtk.bdf_field(""), " " * 8)
        for value in (1.23456789e18, -2.123456789e-15, 1234567.89, -1234567.89, 0.0):
            for text in (vtk.bdf_field(value), vtk.bdf_real(value)):
                self.assertLessEqual(len(text), 8)
                np.testing.assert_allclose(region._number(text), value, rtol=0.025, atol=0)
        with self.assertRaisesRegex(ValueError, "8 characters"):
            vtk.bdf_field("some_long_name")
        with self.assertRaisesRegex(ValueError, "Integer"):
            vtk.bdf_field(123456789)
        for invalid in (float("nan"), float("inf")):
            with self.assertRaisesRegex(ValueError, "finite"):
                vtk.bdf_real(invalid)
        self.assertEqual(region._number("2.45-3"), 0.00245)
        self.assertEqual(region._number("3.4D+2"), 340)
        self.assertEqual(vtk.constraint_coarse_nodes({(2, 0, 0)}, (2, 2, 2), (3, 3, 3), "cell-min-corner"), {2})
        with self.assertRaisesRegex(ValueError, "Unsupported"):
            vtk.constraint_coarse_nodes(set(), (2, 2, 2), (3, 3, 3), "other")

    def test_parsing_vectors_resolutions_and_stl_inputs(self):
        for parse in (surface.vector3, vtk.vector3):
            self.assertEqual(parse("1, 2 -3"), (1, 2, -3))
            with self.assertRaises(argparse.ArgumentTypeError):
                parse("1 2")
        self.assertEqual(cli.parse_positive_int("1,000"), 1000)
        for value in ("-1", "1.25"):
            with self.assertRaises(argparse.ArgumentTypeError):
                cli.parse_positive_int(value)
        self.path.write_bytes(b"vertex 0 0 0")
        with self.assertRaisesRegex(ValueError, "STL vertices"):
            surface.read_ascii_or_binary_stl(self.path)
        self.path.write_bytes(bytes(80) + struct.pack("<I12fH", 1, *range(12), 0))
        np.testing.assert_array_equal(surface.read_ascii_or_binary_stl(self.path), np.arange(3, 12).reshape(1, 3, 3))
