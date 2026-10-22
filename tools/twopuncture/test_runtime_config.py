#!/usr/bin/env python3
"""Check Python initial-data configuration and build routing without compiling.

Run with the project's Python environment (NumPy is required by its input
module): python tools/twopuncture/test_runtime_config.py
Every subprocess is mocked; no solver, MPI job, or evolution program is run.
"""

import contextlib
import io
import os
from pathlib import Path
import subprocess
import sys
import tempfile
from types import SimpleNamespace
import unittest
from unittest.mock import patch


ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))

import AMSS_NCKU_Input as input_data
import generate_TwoPuncture_input as generator
import makefile_and_run as wrapper
from tp_runtime_config import get_twopuncture_settings


class ProcessResult:
    def __init__(self, code=0, output=()):
        self.stdout = output
        self.code = code

    def wait(self):
        return self.code


@contextlib.contextmanager
def working_directory(path):
    previous = Path.cwd()
    os.chdir(path)
    try:
        yield
    finally:
        os.chdir(previous)


class RuntimeConfigurationTests(unittest.TestCase):
    def setUp(self):
        self.settings = patch.multiple(
            input_data,
            TwoPuncture_Preconditioner="mini",
            TwoPuncture_Backend="cpu",
            TwoPuncture_Spectral_Backend="cpu",
        )
        self.settings.start()
        self.addCleanup(self.settings.stop)
        self.quiet = contextlib.redirect_stdout(io.StringIO())
        self.quiet.__enter__()
        self.addCleanup(self.quiet.__exit__, None, None, None)

    def test_old_input_modules_retain_cpu_mini_defaults(self):
        self.assertEqual(
            get_twopuncture_settings(SimpleNamespace()),
            {"preconditioner": "mini", "backend": "cpu", "spectral_backend": "cpu"},
        )

    def test_settings_validate_each_field_strictly(self):
        for name in (
            "TwoPuncture_Preconditioner",
            "TwoPuncture_Backend",
            "TwoPuncture_Spectral_Backend",
        ):
            for value in ("typo", "", None):
                with self.subTest(name=name, value=value):
                    with self.assertRaisesRegex(ValueError, name):
                        get_twopuncture_settings(SimpleNamespace(**{name: value}))

    def test_generator_emits_settings_and_preserves_file_on_invalid_input(self):
        with tempfile.TemporaryDirectory(prefix="tp-config-") as directory:
            output = Path(directory, "AMSS-NCKU-TwoPuncture.input")
            with patch.dict(os.environ, {"AMSS_FILE_DIRECTORY": directory}):
                input_data.TwoPuncture_Preconditioner = "relax"
                input_data.TwoPuncture_Backend = "cuda"
                input_data.TwoPuncture_Spectral_Backend = "cuda"
                generator.generate_AMSSNCKU_TwoPuncture_input()
                contents = output.read_bytes()
                self.assertIn(b"ABE::TP_preconditioner = relax", contents)
                self.assertIn(b"ABE::TP_backend = cuda", contents)
                self.assertIn(b"ABE::TP_spectral_backend = cuda", contents)
                for name in (
                    "TwoPuncture_Preconditioner",
                    "TwoPuncture_Backend",
                    "TwoPuncture_Spectral_Backend",
                ):
                    with self.subTest(name=name), patch.object(input_data, name, "typo"):
                        with self.assertRaisesRegex(ValueError, name):
                            generator.generate_AMSSNCKU_TwoPuncture_input()
                        self.assertEqual(output.read_bytes(), contents)

    def test_cpu_cuda_cpu_builds_install_the_selected_binary(self):
        with tempfile.TemporaryDirectory(prefix="tp-routing-") as directory:
            source_copy = Path(directory, "source-copy")
            cuda_out = Path(directory, "cuda")
            source_copy.mkdir()
            cuda_out.mkdir()
            installed = source_copy / "TwoPunctureABE"
            commands = []

            def build(command, **kwargs):
                commands.append(command)
                self.assertIsInstance(command, list)
                self.assertFalse(kwargs.get("shell", False))
                self.assertNotIn("ABE", command)
                self.assertNotIn("ABEGPU", command)
                self.assertIn("-j3", command)
                if "TwoPunctureABE_cuda" in command:
                    self.assertIn(str(ROOT / "AMSS_NCKU_source"), command)
                    self.assertIn("TP_CUDA_OUT_DIR=" + str(cuda_out), command)
                    (cuda_out / "TwoPunctureABE").write_bytes(b"cuda-binary")
                else:
                    self.assertIn("TwoPunctureABE", command)
                    # A prior installed CUDA binary must not make CPU make a no-op.
                    self.assertIn("-B", command)
                    self.assertIn("USE_CUDA_MPI=1", command)
                    installed.write_bytes(b"cpu-binary")
                return ProcessResult()

            with working_directory(source_copy), patch.dict(
                os.environ, {"TP_CUDA_OUT_DIR": str(cuda_out), "USE_CUDA_MPI": "1"}
            ), patch.object(wrapper.subprocess, "Popen", side_effect=build):
                for backend, spectral, expected in (
                    ("cpu", "cpu", b"cpu-binary"),
                    ("cuda", "cpu", b"cuda-binary"),
                    ("cpu", "cpu", b"cpu-binary"),
                    ("cpu", "cuda", b"cuda-binary"),
                    ("cpu", "cpu", b"cpu-binary"),
                ):
                    with self.subTest(backend=backend, spectral=spectral):
                        input_data.TwoPuncture_Backend = backend
                        input_data.TwoPuncture_Spectral_Backend = spectral
                        wrapper.makefile_TwoPunctureABE(jobs=3)
                        self.assertEqual(installed.read_bytes(), expected)
            self.assertEqual(len(commands), 5)

    def test_invalid_build_settings_do_not_launch_a_subprocess(self):
        with patch.object(wrapper.subprocess, "Popen") as process:
            with patch.object(input_data, "TwoPuncture_Backend", "typo"):
                with self.assertRaises(ValueError):
                    wrapper.makefile_TwoPunctureABE()
            for jobs in (0, -1, "16"):
                with self.subTest(jobs=jobs), self.assertRaises(ValueError):
                    wrapper.makefile_TwoPunctureABE(jobs=jobs)
            process.assert_not_called()

    def test_build_failure_propagates_and_keeps_previous_installed_binary(self):
        with tempfile.TemporaryDirectory(prefix="tp-build-failure-") as directory:
            installed = Path(directory, "TwoPunctureABE")
            installed.write_bytes(b"previous-binary")
            with working_directory(directory), patch.object(
                wrapper.subprocess, "Popen", return_value=ProcessResult(17)
            ), patch.object(wrapper.shutil, "copy2") as install:
                for backend in ("cpu", "cuda"):
                    with self.subTest(backend=backend):
                        input_data.TwoPuncture_Backend = backend
                        with self.assertRaises(subprocess.CalledProcessError) as failure:
                            wrapper.makefile_TwoPunctureABE()
                        self.assertEqual(failure.exception.returncode, 17)
                        self.assertEqual(installed.read_bytes(), b"previous-binary")
                install.assert_not_called()

    def test_solver_failure_propagates_and_keeps_diagnostics(self):
        with tempfile.TemporaryDirectory(prefix="tp-run-failure-") as directory:
            with working_directory(directory), patch.dict(
                os.environ, {"OMP_NUM_THREADS": "2"}
            ), patch.object(
                wrapper.subprocess, "Popen",
                return_value=ProcessResult(23, ("initial-data acceptance failed\n",)),
            ) as process:
                with self.assertRaises(subprocess.CalledProcessError) as failure:
                    wrapper.run_TwoPunctureABE()
                self.assertEqual(failure.exception.returncode, 23)
                self.assertEqual(process.call_args.args[0], "./TwoPunctureABE")
                self.assertEqual(process.call_count, 1)
                self.assertIn(
                    "initial-data acceptance failed",
                    Path("TwoPunctureABE_out.log").read_text(),
                )


if __name__ == "__main__":
    unittest.main(verbosity=2)
