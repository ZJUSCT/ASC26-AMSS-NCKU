"""Execute exactly one independent initial-data solve, then verify its output."""
import argparse
import json
import os
from pathlib import Path
import subprocess
from initial_data_check import digest, inspect, positive, run, write_json


def run_benchmark(args):
    args.oracle_required = True
    # Apply this in run(), before explicit --env overrides, so direct callers
    # receive the same clean benchmark configuration as the command line.
    args.clean_solver_environment = True
    result = run(args)
    directory = Path(args.output).resolve()
    if result['solver_passed']:
        # run() has already persisted passed=false / oracle_status=pending.
        # Interrupted verification must never leave solver-only success.
        try:
            oracle_exe = Path(args.oracle).resolve(strict=True)
            command = [str(oracle_exe), str(directory/'TwoPunctureinput.par'),
                       str(directory/'Ansorg.psid')]
            result['oracle_verification'] = {
                'command': command, 'executable_sha256': digest(oracle_exe),
                'case_sha256': digest(directory/'TwoPunctureinput.par'),
                'ansorg_sha256': digest(directory/'Ansorg.psid'),
            }
            env = {key: value for key, value in os.environ.items()
                   if not key.startswith('AMSS_TP_')}
            env.update(OMP_NUM_THREADS='1', OPENBLAS_NUM_THREADS='1', MKL_NUM_THREADS='1')
            verify = subprocess.run(command, env=env, capture_output=True,
                                    text=True, timeout=60)
            result['oracle_verification']['returncode'] = verify.returncode
            oracle = json.loads(verify.stdout)
            if not isinstance(oracle, dict):
                raise ValueError('oracle output must be a JSON object')
            write_json(directory/'oracle.json', oracle)
            result['oracle'] = oracle
            result['validation'] = inspect(directory)
            result['passed'] = (verify.returncode == 0 and oracle.get('passed') is True
                                and result['validation']['passed'])
            result['oracle_status'] = 'passed' if result['passed'] else 'failed'
        except (OSError, subprocess.SubprocessError, ValueError, KeyError, TypeError) as error:
            oracle = {'passed': False, 'finite': False,
                      'error': f'{type(error).__name__}: {error}'}
            write_json(directory/'oracle.json', oracle)
            result['oracle'] = oracle
            result['oracle_status'] = 'failed'
            result['passed'] = False
    write_json(directory/'run.json', result)
    return result


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--exe', required=True)
    parser.add_argument('--case', required=True)
    parser.add_argument('--output', required=True)
    parser.add_argument('--oracle', required=True)
    parser.add_argument('--threads', type=int, default=1)
    parser.add_argument('--cpus', default='0')
    parser.add_argument('--timeout', type=positive, default=1800)
    parser.add_argument('--env', action='append', default=[])
    parser.add_argument('--solver-arg', action='append', default=[], metavar='ARG',
                        help='repeat to forward native arguments; use --solver-arg=--backend=cuda for flags')
    args = parser.parse_args()
    if args.threads <= 0:
        parser.error('--threads must be positive')
    cpus = set()
    for item in args.cpus.split(','):
        ends = [int(v) for v in item.split('-')]
        cpus.update(range(ends[0], ends[-1] + 1))
    os.sched_setaffinity(0, cpus)
    os.environ.update(OMP_PROC_BIND='close', OMP_PLACES='cores')
    result = run_benchmark(args)
    print(json.dumps(dict(output=str(Path(args.output).resolve()),
        wall_seconds=result.get('wall_seconds'), passed=result['passed'],
        residual=result.get('oracle', {}).get('max_abs_scaled_residual'))), flush=True)
    return 0 if result['passed'] else 1


if __name__ == '__main__':
    raise SystemExit(main())
