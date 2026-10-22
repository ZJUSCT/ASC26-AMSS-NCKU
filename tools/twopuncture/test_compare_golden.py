"""Golden-comparison gates use synthetic files; no solver or evolution runs."""
import json
from pathlib import Path
import shutil
import tempfile
import unittest

import compare_golden as golden_check
import initial_data_check as check
import test_initial_data_check as fixtures


class GoldenComparisonTests(unittest.TestCase):
    def make_fixture(self, root):
        root = Path(root)
        helper = fixtures.BenchmarkOracleTests()
        args = helper.make_args(root)
        candidate = Path(args.output)
        candidate.mkdir()
        shutil.copyfile(args.case, candidate/check.INPUT)
        helper.fake_solver(args.exe, candidate, {}, 1)
        field = candidate/'Ansorg.psid'
        field.write_text(field.read_text().replace('bhy1 = 0.0', 'bhy1 = 4.461538461538462'))
        self.oracle = dict(oracle='original_TwoPunctures_F_of_v', passed=True,
                           finite=True, grid=[2, 2, 2], points=8,
                           max_abs_scaled_residual=1e-13, newton_tolerance=5e-12,
                           adm_tolerance=1e-8, residual_passed=True, mass_passed=True,
                           mass_target_required=False, mass_error_plus=0.0,
                           mass_error_minus=0.0)
        check.write_json(candidate/'oracle.json', self.oracle)
        self.refresh_report(candidate)
        golden = root/'golden'
        golden.mkdir()
        for name in (check.INPUT, 'Ansorg.psid', 'puncture_parameters_new.txt'):
            shutil.copyfile(candidate/name, golden/name)
        field = golden/'Ansorg.psid'
        field.write_text(field.read_text().replace('bhy1 = 4.461538461538462', 'bhy1 = 4.46154'))
        (golden/'TwoPunctureABE_out.log').write_text('Newton: it=5 |F|=4.172275e-12\n')
        return golden, candidate

    def refresh_report(self, candidate):
        check.write_json(candidate/'run.json', dict(passed=True, returncode=0,
            timed_out=False, oracle=self.oracle, validation=check.inspect(candidate)))

    def test_accuracy_passes_without_golden_timing_or_oracle_and_preserves_files(self):
        with tempfile.TemporaryDirectory() as tmp:
            golden, candidate = self.make_fixture(tmp)
            before = {path.name: path.read_bytes() for path in golden.iterdir()}
            result = golden_check.compare(golden, candidate)
            self.assertTrue(result['passed'], result['errors'])
            self.assertNotIn('timing', result)
            self.assertNotIn('speedup', result)
            self.assertFalse(result['golden_log']['independently_recomputed'])
            self.assertEqual(result['golden_log']['reported_final_newton_residual'], 4.172275e-12)
            self.assertGreater(result['ansorg_header']['absolute_linf'], 1e-6)
            self.assertTrue(result['ansorg_header']['passed'])
            self.assertEqual(before, {path.name: path.read_bytes() for path in golden.iterdir()})

    def test_header_rounding_bound_rejects_excess_and_handles_zero(self):
        a = dict.fromkeys(check.HEADER_KEYS, 0.0)
        b = dict(a)
        a['bhy1'], b['bhy1'] = 4.46154, 4.461538461538462
        self.assertTrue(golden_check.header_metrics(a, b)['passed'])
        b['bhy1'] = 4.46154 + 6e-6
        self.assertFalse(golden_check.header_metrics(a, b)['passed'])
        b['bhy1'], b['bhx1'] = 4.46154, 2e-10
        self.assertFalse(golden_check.header_metrics(a, b)['passed'])

    def test_pointwise_field_and_puncture_gates(self):
        for target in ('Ansorg.psid', 'puncture_parameters_new.txt'):
            with self.subTest(target=target), tempfile.TemporaryDirectory() as tmp:
                golden, candidate = self.make_fixture(tmp)
                path = golden/target
                if target == 'Ansorg.psid':
                    path.write_text(path.read_text().replace('data 2 2 2\n0.0', 'data 2 2 2\n1e-4'))
                else:
                    path.write_text(path.read_text().replace('0.5 0.5 1.0', '0.6 0.5 1.0', 1))
                result = golden_check.compare(golden, candidate)
                self.assertFalse(result['passed'])
                self.assertTrue(any('pointwise' in error for error in result['errors']))

    def test_input_grid_and_nonfinite_fail_closed(self):
        for mutation in ('input', 'grid', 'nan', 'truncated'):
            with self.subTest(mutation=mutation), tempfile.TemporaryDirectory() as tmp:
                golden, candidate = self.make_fixture(tmp)
                field = golden/'Ansorg.psid'
                if mutation == 'input':
                    path = golden/check.INPUT
                    path.write_text(path.read_text() + '\n# byte-different input\n')
                elif mutation == 'grid':
                    field.write_text(field.read_text().replace('data 2 2 2', 'data 1 2 4'))
                elif mutation == 'nan':
                    field.write_text(field.read_text().replace('data 2 2 2\n0.0', 'data 2 2 2\nnan'))
                else:
                    field.write_text(field.read_text().rsplit('\n', 2)[0] + '\n')
                result = golden_check.compare(golden, candidate)
                self.assertFalse(result['passed'])
                self.assertTrue(result['errors'])
                json.dumps(result, allow_nan=False)

    def test_candidate_requires_current_successful_original_operator_evidence(self):
        for mutation in ('missing', 'wrong_operator', 'failed_run', 'stale_hash', 'excess_residual'):
            with self.subTest(mutation=mutation), tempfile.TemporaryDirectory() as tmp:
                golden, candidate = self.make_fixture(tmp)
                if mutation == 'missing':
                    (candidate/'oracle.json').unlink()
                elif mutation == 'wrong_operator':
                    self.oracle['oracle'] = 'candidate_self_check'
                    check.write_json(candidate/'oracle.json', self.oracle)
                    self.refresh_report(candidate)
                elif mutation == 'failed_run':
                    report = json.loads((candidate/'run.json').read_text())
                    report['passed'] = False
                    check.write_json(candidate/'run.json', report)
                elif mutation == 'stale_hash':
                    field = candidate/'Ansorg.psid'
                    field.write_text(field.read_text() + '\n')
                else:
                    self.oracle['max_abs_scaled_residual'] = 6e-12
                    check.write_json(candidate/'oracle.json', self.oracle)
                    self.refresh_report(candidate)
                result = golden_check.compare(golden, candidate)
                self.assertFalse(result['passed'])
                self.assertTrue(result['errors'])


if __name__ == '__main__':
    unittest.main()
