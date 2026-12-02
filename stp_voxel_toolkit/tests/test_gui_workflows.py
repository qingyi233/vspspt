"""Exercise the desktop pipeline, dialogs, validation, and background result handling."""
from pathlib import Path
import queue
import tempfile
import unittest
from unittest.mock import Mock, patch

import numpy as np

from test_model_generation import TOOLKIT
import gui
import stp_to_voxel_vtk as cli
from vtk_selection_to_vgm import read_occupancy, read_legacy_vtk


class CadWorkflowTests(unittest.TestCase):
    def test_unicode_step_to_gui_outputs_and_cached_stl(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            step = root / "开孔试件.step"
            gui.gmsh.initialize(interruptible=False)
            try:
                gui.gmsh.option.setNumber("General.Terminal", 0)
                gui.gmsh.model.add("box")
                gui.gmsh.model.occ.addBox(2, 3, 4, 1, 2, 3)
                gui.gmsh.model.occ.synchronize()
                gui.gmsh.write(str(step))
            finally:
                gui.gmsh.finalize()
            out = root / "output"
            config = gui.RunConfig(step, out, 48, 6, 0.6, "z", False, False, True, True)
            q = queue.Queue()
            gui.run_pipeline(config, q)
            grid, origin, spacing = read_occupancy(next(out.glob("*_occupancy*.vtk")))
            self.assertEqual(grid.shape, (2, 4, 6))
            self.assertTrue(grid.all())
            np.testing.assert_allclose(origin, (2, 3, 4))
            np.testing.assert_allclose(spacing, (0.5, 0.5, 0.5))
            self.assertEqual(read_legacy_vtk(next(out.glob("*_surface*.vtk"))).cell_count, 88)
            config.reuse_stl = True
            with patch.object(gui, "step_to_stl", side_effect=AssertionError("unexpected remesh")):
                cached = gui.voxelize_model(config, q, root)
            np.testing.assert_array_equal(cached[0], grid)
            self.assertIn(("done", False), q.queue)

    def test_meshing_failures_release_gmsh_and_leave_previous_output(self):
        with tempfile.TemporaryDirectory() as tmp:
            src, dst = Path(tmp) / "box.step", Path(tmp) / "box.stl"
            src.touch()
            dst.write_bytes(b"previous")
            for api in (gui, cli):
                extra = (queue.Queue(),) if api is gui else ()
                for imported in ([], [(3, 1)]):
                    with self.subTest(api=api.__name__, imported=imported), patch.object(api, "gmsh") as gmsh:
                        gmsh.model.occ.importShapes.return_value = imported
                        gmsh.model.mesh.generate.side_effect = RuntimeError("bad face")
                        with self.assertRaises(RuntimeError):
                            api.step_to_stl(src, dst, None, *extra)
                        gmsh.finalize.assert_called_once()
                        self.assertEqual(dst.read_bytes(), b"previous")

    def test_quad_split_preserves_vertices_and_rejects_unsupported_elements(self):
        points = np.eye(4, 3)
        for api in (gui, cli):
            with patch.object(api, "gmsh") as gmsh:
                mesh = gmsh.model.mesh
                mesh.getNodes.return_value = ([8, 10, 12, 14], points.ravel(), [])
                mesh.getElements.return_value = ([3], [], [[8, 10, 12, 14]])
                mesh.getElementProperties.return_value = ("quad", 2, 1, 4, [], 4)
                np.testing.assert_array_equal(api.collect_gmsh_triangles(), points[[0, 1, 2, 0, 2, 3]])
                mesh.getElementProperties.return_value = ("unknown", 2, 1, 8, [], 4)
                with self.assertRaisesRegex(RuntimeError, "Unsupported"):
                    api.collect_gmsh_triangles()


class GuiStateTests(unittest.TestCase):
    def setUp(self):
        temp = tempfile.TemporaryDirectory()
        self.addCleanup(temp.cleanup)
        self.root = Path(temp.name)
        self.app = gui.VoxelGui()
        self.app.withdraw()
        self.addCleanup(self.app.destroy)

    def test_solve_worker_success_failure_and_error(self):
        a = self.app
        vgm = self.root / "analysis.vgm"
        vgm.touch()
        a.solve_vgm_var.set(str(vgm))
        a.solve_solver_bin_var.set(str(self.root))
        a.solve_work_root_var.set(str(self.root / "work"))
        a.solve_out_var.set(str(self.root / "out"))
        with self.assertRaisesRegex(ValueError, "DLUTFEM"):
            a._parse_solve_config()
        (self.root / "DLUTFEM.exe").touch()
        with patch.object(a, "_begin_task") as start:
            a._start_solve()
        target, config, _ = start.call_args.args
        for result, status in ((0, "求解完成"), (2, "求解失败"), (OSError("bad solver"), "失败")):
            with self.subTest(result=result), patch.object(gui, "run_dlutfem", side_effect=[result]), patch.object(gui.messagebox, "showerror") as error:
                target(config)
                a._poll_queue()
                self.assertEqual(a.status_var.get(), status)
                self.assertEqual(error.called, result != 0)
                self.assertEqual(str(a.solve_button["state"]), "normal")

    def test_busy_requests_and_stale_worker_results(self):
        a = self.app
        a.worker = Mock()
        a.worker.is_alive.return_value = True
        with patch.object(a, "_begin_task") as start, patch.object(gui.messagebox, "showerror") as dialogs:
            for action in (a._start, a._start_grid_count, a._start_solve, a._start_non_design):
                action()
            start.assert_not_called()
            dialogs.assert_not_called()
        for g, l, expected in [(-1, 0, "网格设置已变更"), (0, -1, "载荷选区已变更")]:
            a.queue.put(("grid_counts", a.grid_count_revision + g, a.load_count_revision + l, 17, 3))
            a._poll_queue()
            self.assertIn(expected, a.status_var.get())
            self.assertNotIn("3", a.load_count_var.get())

    def test_dialogs_only_update_on_selection(self):
        a = self.app
        for dialog, variable, browse in [
            ("askopenfilename", a.step_var, a._browse_step),
            ("askdirectory", a.out_var, lambda: a._browse_directory(a.out_var)),
            ("askopenfilename", a.vgm_load_var, lambda: a._browse_selection(a.vgm_load_var)),
            ("askopenfilename", a.solve_vgm_var, lambda: a._browse_file(a.solve_vgm_var, ("VGM", "*.vgm"))),
            ("asksaveasfilename", a.non_design_output_var, a._browse_non_design_output),
        ]:
            with self.subTest(dialog=dialog), patch.object(gui.filedialog, dialog, side_effect=["selected", ""]):
                browse()
                self.assertEqual(variable.get(), "selected")
                browse()
                self.assertEqual(variable.get(), "selected")

    def test_invalid_config_reports_problem_before_starting(self):
        a = self.app
        with patch.object(gui.messagebox, "showerror") as error, patch.object(a, "_begin_task") as start:
            for method in (a._start, a._start_grid_count, a._start_solve, a._start_non_design):
                method()
                self.assertTrue(error.called)
                error.reset_mock()
            start.assert_not_called()
        a.step_var.set(str(TOOLKIT / "tests/fixtures/tangent_hole.stl"))
        a.out_var.set(str(self.root))
        for var in (a.write_occ_var, a.write_surface_var, a.write_vgm_var):
            var.set(False)
        with self.assertRaisesRegex(ValueError, "输出格式"):
            a._parse_config()
        for text in ("", "-2", "1.5"):
            with self.assertRaises(ValueError):
                gui.parse_positive_int(text, "数量")
        with self.assertRaises(ValueError):
            gui.parse_vector3("1,2", "方向")
