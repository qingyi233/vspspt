"""Exercise solver staging in isolated directories with a controlled child process."""
import contextlib
import io
from pathlib import Path
import subprocess
import sys
import tempfile
import unittest
from unittest.mock import patch

from test_model_generation import TOOLKIT
import benchmark_time_comparison as benchmark
import run_dlutfem as solver


class SolverTests(unittest.TestCase):
    def setUp(self):
        temp = tempfile.TemporaryDirectory()
        self.addCleanup(temp.cleanup)
        self.root = Path(temp.name).resolve()
        self.vgm = self.root / "模型.vgm"
        self.vgm.write_bytes(b"model")
        self.bin = self.root / "solver"
        self.bin.mkdir()
        (self.bin / "DLUTFEM.exe").touch()
        self.work = self.root / "work"
        self.out = self.root / "results"

    def test_staging_command_output_log_and_return_code(self):
        (self.bin / "data").mkdir()
        (self.bin / "data" / "material").write_bytes(b"runtime")
        (self.bin / "stale.vgm").touch()
        for code in (0, 13):
            job = "beam"
            run = self.work / "run" / job
            (run / "stale").mkdir(parents=True)
            (run / "leftover.txt").touch()

            def launch(args, **kwargs):
                self.assertEqual(args, [str(self.work / "bin/DLUTFEM.exe"), "-i", str(run / "input.vgm"),
                                        "-w", str(run), "-j", job])
                self.assertEqual(kwargs["cwd"], self.work / "bin")
                self.assertTrue(kwargs["env"]["PATH"].startswith(str(kwargs["cwd"])))
                self.assertEqual((run / "input.vgm").read_bytes(), b"model")
                self.assertFalse((run / "stale").exists())
                (run / "result.h5").write_bytes(b"result")
                (run / "irrelevant.bin").touch()
                return subprocess.CompletedProcess(args, code, stdout=["calculation\n"])

            # Wrap the subprocess boundary only. All file copies and log writes are real.
            def child(*args, **kwargs):
                proc = launch(*args, **kwargs)
                proc.wait = lambda: proc.returncode
                return proc

            messages = []
            with patch.object(solver.subprocess, "Popen", side_effect=child):
                self.assertEqual(solver.run_dlutfem(self.vgm, self.bin, self.work, self.out,
                                                    job, bool(code), messages.append), code)
            self.assertEqual((self.work / "bin/data/material").read_bytes(), b"runtime")
            self.assertFalse((self.work / "bin/stale.vgm").exists())
            self.assertEqual({p.name for p in self.out.iterdir()}, {"result.h5", "beam.dlutfem.log"})
            self.assertEqual((self.out / "beam.dlutfem.log").read_text(), "calculation\n")
            self.assertIn("calculation", messages)

    def test_staging_validation(self):
        for source, binary, workspace, error in [
            (self.root / "missing", self.bin, self.work, FileNotFoundError),
            (self.vgm, self.root, self.work, FileNotFoundError),
            (self.vgm, self.bin, self.root / "临时", ValueError),
        ]:
            with self.subTest(source=source, binary=binary, workspace=workspace), self.assertRaises(error):
                solver.run_dlutfem(source, binary, workspace, self.out, None, False)
        self.assertEqual(solver.safe_job_name(" .测 试. "), "job")
        self.assertEqual(solver.safe_job_name("a b-1"), "a_b-1")

    def test_reject_input_inside_directory_to_be_cleared(self):
        source = self.work / "run/beam/important.vgm"
        source.parent.mkdir(parents=True)
        source.write_bytes(b"preserve")
        with self.assertRaisesRegex(ValueError, "directory"):
            solver.run_dlutfem(source, self.bin, self.work, self.out, "beam", False)
        self.assertEqual(source.read_bytes(), b"preserve")

    def test_refresh_rejects_same_source_and_destination(self):
        with self.assertRaisesRegex(ValueError, "overlap"):
            solver.copy_solver_runtime(self.bin, self.bin, refresh=True)
        self.assertTrue((self.bin / "DLUTFEM.exe").exists())

    def test_solver_cli_forwards_result(self):
        with patch.object(sys, "argv", ["solver", "--vgm", str(self.vgm)]), patch.object(
                solver, "run_dlutfem", return_value=7) as run, self.assertRaises(SystemExit) as raised:
            solver.main()
        self.assertEqual(raised.exception.code, 7)
        self.assertEqual(run.call_args.args[3], self.root / "dlutfem_result")


class BenchmarkTests(unittest.TestCase):
    def test_runs_both_backends_with_identical_geometry_and_resolution(self):
        with patch.object(sys, "argv", ["bench", "--input", "model with spaces.step", "--resolution", "24"]), patch.object(
                benchmark.subprocess, "run", return_value=subprocess.CompletedProcess([], 0, "ok")) as run, contextlib.redirect_stdout(io.StringIO()):
            benchmark.main()
        first, second = [call.args[0] for call in run.call_args_list]
        self.assertEqual(first[2:], ["--input", "model with spaces.step", "--resolution", "24", "--reuse-stl"])
        self.assertEqual(second, [*first, "--python"])

    def test_failed_case_propagates_status_and_stderr(self):
        with patch.object(benchmark.subprocess, "run", return_value=subprocess.CompletedProcess([], 3, "", "bad mesh")), contextlib.redirect_stdout(io.StringIO()) as log, self.assertRaises(SystemExit) as raised:
            benchmark.run_case("sample", [])
        self.assertEqual(raised.exception.code, 3)
        self.assertIn("bad mesh", log.getvalue())
