"""Failure-path tests; no solver or evolution executable is launched."""
import json
from pathlib import Path
import subprocess
import tempfile
from types import SimpleNamespace
import unittest
from unittest import mock

import initial_data_check as check
import benchmark


class ValidationTests(unittest.TestCase):
    def test_missing_outputs_fail(self):
        with tempfile.TemporaryDirectory() as tmp:
            result = check.inspect(tmp)
        self.assertFalse(result["passed"])
        self.assertTrue(result["errors"])

    def test_log_nan_fails_even_after_finite_residual(self):
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp) / "solver.log"
            path.write_text("Newton: it=1 |F|=1e-13\nADM mass error: M_p_err=nan, M_m_err=0\n")
            with self.assertRaises(ValueError):
                check.parse_log(path)

    def test_ansorg_truncated_and_nan_fail(self):
        header = "\n".join(key + " = 1" for key in check.HEADER_KEYS)
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp) / "Ansorg.psid"
            path.write_text(header + "\ndata 2 1 1\n1\n")
            with self.assertRaises(ValueError):
                check.parse_ansorg(path)
            path.write_text(header + "\ndata 2 1 1\n1\nnan\n")
            with self.assertRaises(ValueError):
                check.parse_ansorg(path)

    def test_probe_precision_is_preferred(self):
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp) / "solver.log"
            path.write_text("Newton: it=1 |F|=5.000000e-12\nPROBE_RESULT residual_inf=5.00000001e-12 finite=1 pass=0\n")
            self.assertGreater(check.parse_log(path)["final_residual_linf"], 5e-12)

    def test_zero_reference_and_pointwise_tolerance(self):
        result = check.norm_metrics([0.0, 0.0], [1e-8, 0.0], 1e-10, 1e-8)
        self.assertFalse(result["passed"])
        self.assertIsNone(result["relative_l2"])
        self.assertEqual(result["failed_point_count"], 1)
        json.dumps(result, allow_nan=False)

    def test_timeout_marked_failed_and_process_killed(self):
        process = mock.Mock(pid=12345)
        process.wait.side_effect = [subprocess.TimeoutExpired("TwoPunctureABE", 0.01), -9]
        with tempfile.TemporaryDirectory() as tmp, mock.patch.object(check.subprocess, "Popen", return_value=process), mock.patch.object(check.os, "killpg", create=True) as killpg:
            result = check.execute_native("TwoPunctureABE", tmp, {}, 0.01)
            self.assertTrue(result["timed_out"])
            self.assertEqual(result["returncode"], -9)
            self.assertEqual(killpg.call_count + process.kill.call_count, 1)

    def test_shell_scripts_forbidden(self):
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp) / "TwoPunctureABE"
            path.write_text("#!/bin/sh\n./evolution\n")
            with self.assertRaises(ValueError):
                check.check_native(path)


class BenchmarkOracleTests(unittest.TestCase):
    def make_args(self, folder):
        folder = Path(folder)
        params = dict.fromkeys(check.REQUIRED, 0.0)
        params.update(mp=0.5, mm=0.5, b=3, Mp=0.5, Mm=0.5,
                      admtol=1e-8, Newtontol=5e-12, nA=2, nB=2, nphi=2, Newtonmaxit=5)
        case = folder/'case.par'
        case.write_text('\n'.join(f'ABE::{k} = {v}' for k, v in params.items()))
        exe = folder/'TwoPunctureABE'
        exe.write_bytes(b'\x7fELF')
        oracle = folder/'residual_oracle'
        oracle.write_bytes(b'not executed; subprocess mocked')
        return SimpleNamespace(exe=str(exe), case=str(case), output=str(folder/'run'),
                               oracle=str(oracle), threads=1, timeout=1,
                               env=['AMSS_TP_PRECONDITIONER=relax', 'AMSS_TP_NRELAX=200'])

    def fake_solver(self, exe, directory, environment, timeout):
        directory = Path(directory)
        header = {key: 0.0 for key in check.HEADER_KEYS}
        header.update(bhmass1=0.5, bhmass2=0.5)
        (directory/'Ansorg.psid').write_text(
            '\n'.join(f'{k} = {v}' for k, v in header.items()) +
            '\ndata 2 2 2\n' + '0.0\n'*8)
        rows = [[0.0]*3 for _ in range(8)]
        rows[0] = rows[4] = [0.5, 0.5, 1.0]
        (directory/'puncture_parameters_new.txt').write_text(
            '\n'.join(' '.join(map(str, row)) for row in rows))
        (directory/'solver.log').write_text(
            'Newton: it=1 |F|=1e-13\nInitial data is successfully producede!!\n')
        return {'wall_seconds': 1.0, 'returncode': 0, 'timed_out': False}

    def test_oracle_errors_persist_failure_not_solver_success(self):
        failures = [subprocess.TimeoutExpired('oracle', 60), OSError('cannot launch'),
                    subprocess.CompletedProcess([], 0, 'not json'),
                    subprocess.CompletedProcess([], 0, '[]'),
                    subprocess.CompletedProcess([], 1,
                        '{"passed":true,"finite":true,"max_abs_scaled_residual":0}')]
        for failure in failures:
            with self.subTest(failure=failure), tempfile.TemporaryDirectory() as tmp:
                args = self.make_args(tmp)

                def verify(*unused, **keywords):
                    pending = json.loads((Path(args.output)/'run.json').read_text())
                    self.assertFalse(pending['passed'])
                    self.assertTrue(pending['solver_passed'])
                    self.assertEqual(pending['oracle_status'], 'pending')
                    self.assertEqual(pending['recorded_environment']['AMSS_TP_PRECONDITIONER'], 'relax')
                    if isinstance(failure, BaseException):
                        raise failure
                    return failure

                with mock.patch.object(check, 'execute_native', side_effect=self.fake_solver), \
                     mock.patch.object(benchmark.subprocess, 'run', side_effect=verify):
                    result = benchmark.run_benchmark(args)
                saved = json.loads((Path(args.output)/'run.json').read_text())
                self.assertFalse(result['passed'])
                self.assertFalse(saved['passed'])
                self.assertEqual(saved['oracle_status'], 'failed')
                self.assertTrue((Path(args.output)/'oracle.json').exists())

    def test_interrupted_oracle_leaves_pending_failure(self):
        with tempfile.TemporaryDirectory() as tmp:
            args = self.make_args(tmp)
            with mock.patch.object(check, 'execute_native', side_effect=self.fake_solver), \
                 mock.patch.object(benchmark.subprocess, 'run', side_effect=KeyboardInterrupt):
                with self.assertRaises(KeyboardInterrupt):
                    benchmark.run_benchmark(args)
            saved = json.loads((Path(args.output)/'run.json').read_text())
            self.assertFalse(saved['passed'])
            self.assertEqual(saved['oracle_status'], 'pending')

    def test_success_requires_oracle_but_raw_inspect_remains_supported(self):
        with tempfile.TemporaryDirectory() as tmp:
            args = self.make_args(tmp)
            with mock.patch.object(check, 'execute_native', side_effect=self.fake_solver):
                raw = check.run(args)
            self.assertTrue(raw['passed'])
            self.assertTrue(check.inspect(args.output)['passed'])
            comparison = check.compare(SimpleNamespace(reference=args.output,
                candidate=args.output, require_oracle=True))
            self.assertFalse(comparison['passed'])
            self.assertTrue(any('oracle' in error for error in comparison['errors']))

            args.output = str(Path(tmp)/'verified')
            valid = subprocess.CompletedProcess([], 0,
                '{"passed":true,"finite":true,"max_abs_scaled_residual":1e-13}')
            with mock.patch.object(check, 'execute_native', side_effect=self.fake_solver), \
                 mock.patch.object(benchmark.subprocess, 'run', return_value=valid):
                result = benchmark.run_benchmark(args)
            self.assertTrue(result['passed'])
            self.assertEqual(result['oracle_status'], 'passed')
            self.assertEqual(result['oracle_verification']['ansorg_sha256'],
                             check.digest(Path(args.output)/'Ansorg.psid'))
            self.assertTrue(check.inspect(args.output)['independent_oracle']['passed'])


if __name__ == "__main__":
    unittest.main()
