"""Build an instrumented extension in isolation and exercise the same test suite."""
import os
from pathlib import Path
import shutil
import subprocess
import sys
import tempfile


def main():
    toolkit = Path(__file__).resolve().parents[1]
    source = toolkit / "cpp_cvoxelise"
    report = toolkit.parent / "test-results/native/index.html"
    report.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory(prefix="voxel_native_tests_", dir=report.parent) as scratch:
        scratch = Path(scratch).resolve()
        # Only copy application code and tests, never local CAD datasets or the production extension.
        stage = scratch / toolkit.name
        stage.mkdir()
        for path in toolkit.glob("*.py"):
            shutil.copy2(path, stage)
        shutil.copytree(toolkit / "tests", stage / "tests", ignore=shutil.ignore_patterns("__pycache__"))
        runtime = stage / "pyvoxel_runtime"
        runtime.mkdir()
        for path in (toolkit / "pyvoxel_runtime").glob("*.py"):
            shutil.copy2(path, runtime)
        subprocess.run(["powershell", "-NoProfile", "-ExecutionPolicy", "Bypass", "-File",
                        str(source / "build_mingw.ps1"), "-Python", sys.executable,
                        "-CoverageBuildDir", str(runtime)], check=True)
        suite = subprocess.run([sys.executable, "-m", "unittest", "discover", "-s", str(stage / "tests"), "-v"],
                               cwd=scratch, env={**os.environ, "OMP_NUM_THREADS": "2"})
        codec_test = runtime / "test_base64.exe"
        subprocess.run(["g++", "-std=c++17", "--coverage", "-O0", "-I", str(source),
                        str(toolkit / "tests/test_base64.cpp"), str(source / "base64.cpp"),
                        "-o", str(codec_test)], check=True)
        subprocess.run([str(codec_test)], check=True)
        if not list(runtime.glob("*Voxel.gcda")):
            raise RuntimeError("The instrumented extension produced no coverage counters")
        subprocess.run([sys.executable, "-m", "gcovr", "--root", str(toolkit.parent),
                        "--filter", "stp_voxel_toolkit/cpp_cvoxelise/", "--html-details", str(report),
                        "--print-summary", str(runtime)], cwd=toolkit.parent, check=True)
        print(report)
        return suite.returncode


if __name__ == "__main__":
    sys.exit(main())
