#!/usr/bin/env python3
"""Compare initial-data accuracy against an unchanged historical golden output.

No solver, evolution, or historical timing is run or inferred. Golden Ansorg
headers have only six significant digits, so they cannot reconstruct a strict
Newton residual. The candidate must have its own original-operator validation.
"""
import argparse
import json
import math
from pathlib import Path
import sys

from initial_data_check import (HEADER_KEYS, INPUT, digest, inspect, norm_metrics,
                                parse_ansorg, parse_case, parse_log,
                                parse_punctures, write_json)


def read_json_object(path):
    value = json.loads(Path(path).read_text())
    if not isinstance(value, dict):
        raise ValueError(f'{path}: expected a JSON object')
    return value


def finite_metrics(reference, candidate, atol, rtol):
    metrics = norm_metrics(reference, candidate, atol, rtol)
    # Finite inputs can still overflow when differences or norms are computed.
    json.dumps(metrics, allow_nan=False)
    return metrics


def header_metrics(reference, candidate):
    a = [reference[key] for key in HEADER_KEYS]
    b = [candidate[key] for key in HEADER_KEYS]
    metrics = finite_metrics(a, b, 0.0, 0.0)
    fields, failed = [], []
    for index, (key, ref, value) in enumerate(zip(HEADER_KEYS, a, b)):
        rounding = 0.0 if ref == 0.0 else 0.5 * 10.0**(math.floor(math.log10(abs(ref))) - 5)
        floating_slack = 8 * sys.float_info.epsilon * max(abs(ref), abs(value))
        bound = rounding + 1e-10 + floating_slack
        delta = abs(ref - value)
        passed = delta <= bound
        if not passed:
            failed.append(index)
        fields.append(dict(key=key, golden=ref, candidate=value,
                           absolute_difference=delta, rounding_bound=rounding,
                           floating_slack=floating_slack,
                           allowed_absolute_difference=bound, passed=passed))
    metrics.pop('atol')
    metrics.pop('rtol')
    metrics.update(golden_significant_digits=6, absolute_slack=1e-10,
                   criterion='six-digit golden rounding bound + 1e-10 + 8 epsilon relative',
                   fields=fields, failed_point_count=len(failed),
                   first_failed_indices=failed[:10], passed=not failed)
    return metrics


def compare(golden, candidate):
    golden, candidate = Path(golden).resolve(), Path(candidate).resolve()
    result = dict(kind='initial_data_golden_accuracy_comparison',
                  golden=str(golden), candidate=str(candidate), passed=False, errors=[],
                  scope='Accuracy only; no historical timing or speedup comparison.',
                  golden_residual_status=(
                      'Not independently recomputed: six-significant-digit golden '
                      'bare-mass metadata cannot reconstruct a strict Newton residual.'))
    try:
        parsed = {}
        for label, directory in (('golden', golden), ('candidate', candidate)):
            case = parse_case(directory/INPUT)
            field = parse_ansorg(directory/'Ansorg.psid')
            punctures = parse_punctures(directory/'puncture_parameters_new.txt')
            shape = tuple(int(case[key]) for key in ('nA', 'nB', 'nphi'))
            if field['shape'] != shape:
                raise ValueError(label + ' field dimensions differ from its input')
            parsed[label] = dict(case=case, field=field, punctures=punctures)
            result[label + '_files'] = dict(
                input_sha256=digest(directory/INPUT),
                ansorg_sha256=digest(directory/'Ansorg.psid'),
                puncture_parameters_sha256=digest(directory/'puncture_parameters_new.txt'),
                grid=list(shape), points=len(field['values']), finite=True)

        if result['golden_files']['input_sha256'] != result['candidate_files']['input_sha256']:
            raise ValueError('input SHA-256 differs: golden and candidate must use identical input')
        if result['golden_files']['grid'] != result['candidate_files']['grid']:
            raise ValueError('golden and candidate grid dimensions differ')

        # The reference is historical output, not a newly benchmarked run. Only
        # the candidate needs current run/oracle success and matching file hashes.
        report = read_json_object(candidate/'run.json')
        oracle = read_json_object(candidate/'oracle.json')
        if report.get('passed') is not True or report.get('returncode') != 0 or report.get('timed_out'):
            raise ValueError('candidate run did not complete successfully')
        if (oracle.get('oracle') != 'original_TwoPunctures_F_of_v'
                or oracle.get('passed') is not True or oracle.get('finite') is not True):
            raise ValueError('candidate original-operator oracle is missing or failed')
        if report.get('oracle') != oracle:
            raise ValueError('candidate run and oracle.json results disagree')
        current = inspect(candidate)
        if not current['passed']:
            raise ValueError('candidate validation failed: ' + '; '.join(current['errors']))
        saved = report.get('validation', {})
        if (saved.get('case_sha256') != current['case_sha256'] or
                any(saved.get(key, {}).get('sha256') != current[key]['sha256']
                    for key in ('ansorg', 'punctures'))):
            raise ValueError('candidate run report hashes do not match current output files')
        case = parsed['candidate']['case']
        if (oracle.get('grid') != result['candidate_files']['grid'] or
                oracle.get('points') != result['candidate_files']['points'] or
                oracle.get('newton_tolerance') != case['Newtontol'] or
                oracle.get('adm_tolerance') != case['admtol'] or
                oracle.get('residual_passed') is not True or
                oracle.get('mass_passed') is not True):
            raise ValueError('candidate oracle grid, tolerances, or acceptance checks disagree')
        for name in ('max_abs_scaled_residual', 'mass_error_plus', 'mass_error_minus'):
            value = oracle.get(name)
            if isinstance(value, bool) or not isinstance(value, (int, float)) or not math.isfinite(value) or value < 0:
                raise ValueError('candidate oracle has invalid ' + name)
        require_mass = case['mp'] < 0 or case['mm'] < 0
        if (oracle['max_abs_scaled_residual'] > case['Newtontol'] or
                oracle.get('mass_target_required') is not require_mass or
                (require_mass and max(oracle['mass_error_plus'], oracle['mass_error_minus']) > case['admtol'])):
            raise ValueError('candidate original-operator residual or ADM mass exceeds input tolerance')
        result['candidate_validation'] = dict(
            run_sha256=digest(candidate/'run.json'), oracle_sha256=digest(candidate/'oracle.json'),
            original_operator=oracle, file_hashes_match_run=True, passed=True)

        # Include an available reference log as reported evidence only. It is
        # never treated as an independently recomputed residual or timing proof.
        for log_name in ('TwoPunctureABE_out.log', 'solver.log'):
            log_path = golden/log_name
            if log_path.is_file():
                logged = parse_log(log_path)
                result['golden_log'] = dict(path=str(log_path), sha256=digest(log_path),
                    reported_final_newton_residual=logged['final_residual_linf'],
                    independently_recomputed=False)
                break

        a, b = parsed['golden'], parsed['candidate']
        result['spectral_values'] = finite_metrics(a['field']['values'], b['field']['values'], 1e-10, 1e-8)
        result['puncture_parameters'] = finite_metrics(sum(a['punctures'], []), sum(b['punctures'], []), 1e-9, 1e-8)
        result['ansorg_header'] = header_metrics(a['field']['header'], b['field']['header'])
        for key in ('spectral_values', 'puncture_parameters', 'ansorg_header'):
            if not result[key]['passed']:
                result['errors'].append(key + ' exceeds its pointwise acceptance bounds')
        result['passed'] = not result['errors']
    except (OSError, ValueError, KeyError, TypeError, AttributeError, OverflowError) as error:
        result['errors'].append(f'{type(error).__name__}: {error}')
    return result


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--golden', type=Path, required=True)
    parser.add_argument('--candidate', type=Path, required=True)
    parser.add_argument('--json', type=Path, required=True)
    args = parser.parse_args()
    # The result must not overwrite any file within the historical reference.
    golden = args.golden.resolve()
    output = args.json.resolve()
    if output == golden or golden in output.parents:
        parser.error('--json must be outside the unchanged golden directory')
    result = compare(args.golden, args.candidate)
    write_json(args.json, result)
    print(json.dumps(result, indent=2, allow_nan=False))
    return 0 if result['passed'] else 1


if __name__ == '__main__':
    raise SystemExit(main())
