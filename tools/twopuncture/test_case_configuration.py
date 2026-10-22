"""Synthetic provenance and GPU-suite routing checks; no numerical jobs run."""
import contextlib
import io
import json
from pathlib import Path
import subprocess
import sys
import tempfile
import unittest
from unittest.mock import patch

import initial_data_check as check
import run_gpu_suite


def case_text():
    values = dict.fromkeys(check.REQUIRED, 0)
    values.update(mp=0.5, mm=0.5, b=1, Mp=0.5, Mm=0.5, admtol=1e-8,
                  Newtontol=5e-12, nA=2, nB=2, nphi=2, Newtonmaxit=10)
    return ''.join('ABE::{} = {}\n'.format(key, value) for key, value in sorted(values.items()))


class CaseConfigurationTests(unittest.TestCase):
    def prepare(self, directory, generated, golden):
        root = Path(directory)
        repository = root/'repository'
        repository.mkdir()
        input_module = root/'input.py'
        input_module.write_text('# synthetic configuration; no solver imports\n')
        (repository/'generate_TwoPuncture_input.py').write_text(
            'import os\nfrom pathlib import Path\n'
            'def generate_AMSSNCKU_TwoPuncture_input():\n'
            '    output = Path(os.environ["AMSS_FILE_DIRECTORY"])\n'
            '    output.mkdir(parents=True)\n'
            '    (output / "AMSS-NCKU-TwoPuncture.input").write_text(' + repr(generated) + ')\n')
        golden_directory = root/'golden'/'AMSS_NCKU_output'
        golden_directory.mkdir(parents=True)
        for name in ('Ansorg.psid', 'puncture_parameters_new.txt', 'TwoPunctureABE_out.log'):
            (golden_directory/name).write_text('synthetic archived evidence\n')
        (golden_directory/check.INPUT).write_text(golden)
        before = {path.name: path.read_bytes() for path in golden_directory.iterdir()}
        output = root/'prepared'
        process = subprocess.run([
            sys.executable, str(Path(__file__).with_name('prepare_user_case.py')),
            '--input-module', str(input_module), '--repository', str(repository),
            '--golden', str(golden_directory.parent), '--output', str(output),
        ], capture_output=True, text=True, timeout=30)
        report = json.loads((output/'provenance.json').read_text())
        self.assertEqual(before, {path.name: path.read_bytes() for path in golden_directory.iterdir()})
        self.assertEqual(report['generated_sha256'], check.digest(output/'generated/AMSS-NCKU-TwoPuncture.input'))
        self.assertEqual(report['golden_input_sha256'], check.digest(golden_directory/check.INPUT))
        return process, report

    def test_metadata_difference_keeps_physics_and_both_hashes(self):
        with tempfile.TemporaryDirectory() as directory:
            process, report = self.prepare(directory, case_text() + 'ABE::TP_backend = cuda\n', case_text())
            self.assertEqual(process.returncode, 0, process.stderr)
            self.assertTrue(report['physical_input_matches_golden'])
            self.assertFalse(report['byte_input_matches_golden'])
            self.assertFalse(report['input_matches_golden'])
            self.assertEqual(report['physical_parameter_differences'], {})
            self.assertEqual(report['solver_metadata']['differences'],
                             {'TP_backend': {'generated': 'cuda', 'golden': None}})

    def test_identical_input_records_byte_and_physical_equality(self):
        with tempfile.TemporaryDirectory() as directory:
            process, report = self.prepare(directory, case_text(), case_text())
            self.assertEqual(process.returncode, 0, process.stderr)
            self.assertTrue(report['physical_input_matches_golden'])
            self.assertTrue(report['byte_input_matches_golden'])
            self.assertEqual(report['solver_metadata']['differences'], {})

    def test_physics_grid_and_tolerance_changes_fail(self):
        for key, old, new in (('b', '1', '2'), ('nA', '2', '3'), ('Newtontol', '5e-12', '6e-12')):
            with self.subTest(key=key), tempfile.TemporaryDirectory() as directory:
                changed = case_text().replace(f'ABE::{key} = {old}\n', f'ABE::{key} = {new}\n')
                process, report = self.prepare(directory, changed, case_text())
                self.assertNotEqual(process.returncode, 0)
                self.assertFalse(report['physical_input_matches_golden'])
                self.assertIn(key, report['physical_parameter_differences'])

    def test_invalid_metadata_fails_even_with_unchanged_physics(self):
        with tempfile.TemporaryDirectory() as directory:
            process, report = self.prepare(directory, case_text() + 'ABE::TP_backend = typo\n', case_text())
            self.assertNotEqual(process.returncode, 0)
            self.assertFalse(report['physical_input_matches_golden'])
            self.assertIn('invalid solver setting', report['error'])

    def test_gpu_suite_defaults_to_cli_and_rejects_metadata_in_environment_mode(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            case = root/check.INPUT
            case.write_text(case_text() + 'ABE::TP_backend = cpu\n')
            output = root/'runs'
            arguments = ['run_gpu_suite.py', '--case', str(case), '--build', str(root/'build'),
                         '--output', str(output), '--variants', 'gpu_mini', '--repeats', '1']
            with patch.object(sys, 'argv', arguments), patch.object(run_gpu_suite.subprocess, 'run') as run, \
                 contextlib.redirect_stdout(io.StringIO()):
                run_gpu_suite.main()
                command = run.call_args.args[0]
                self.assertIn('--solver-arg=--backend=cuda', command)
                self.assertIn('--solver-arg=--spectral-backend=cuda', command)
                self.assertNotIn('ABE', command)
                self.assertNotIn('ABEGPU', command)
            rejected_output = root/'rejected'
            arguments[arguments.index(str(output))] = str(rejected_output)
            with patch.object(sys, 'argv', arguments + ['--selection-source', 'environment']), \
                 patch.object(run_gpu_suite.subprocess, 'run') as run, \
                 contextlib.redirect_stderr(io.StringIO()) as error:
                with self.assertRaises(SystemExit) as failure:
                    run_gpu_suite.main()
                self.assertEqual(failure.exception.code, 2)
                self.assertIn('parameter-file choices override environment', error.getvalue())
                run.assert_not_called()
                self.assertFalse(rejected_output.exists())


if __name__ == '__main__':
    unittest.main(verbosity=2)
