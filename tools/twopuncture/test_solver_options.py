#!/usr/bin/env python3
"""Check native CPU/CUDA option resolution without starting a solve or evolution.

Usage: python test_solver_options.py --cpu-exe BUILD/mini/TwoPunctureABE
       --cuda-exe BUILD/cuda/TwoPunctureABE [--oracle BUILD/oracle/residual_oracle]
"""
import argparse
import json
import os
from pathlib import Path
import re
import subprocess
import tempfile

from initial_data_check import check_native, digest, parse_case, write_json


def require(condition, message):
    if not condition:
        raise AssertionError(message)


def clean_environment():
    environment = {key: value for key, value in os.environ.items() if not key.startswith('AMSS_TP_')}
    # --check-options must only check compiled capabilities, not initialize a
    # device or solve. Hide all devices to make this boundary testable.
    environment.update(OMP_NUM_THREADS='1', OPENBLAS_NUM_THREADS='1', MKL_NUM_THREADS='1', CUDA_VISIBLE_DEVICES='')
    return environment


def selections(preconditioner='mini', backend='cpu', spectral='cpu', source='cli'):
    return dict(preconditioner=preconditioner, backend=backend, spectral_backend=spectral,
                preconditioner_source=source, backend_source=source, spectral_source=source)


def check_binary(executable, label, has_cuda):
    executable = check_native(executable)
    checks = []
    with tempfile.TemporaryDirectory(prefix='tp_options_') as tmp:
        root = Path(tmp)

        def invoke(name, options=(), settings=None, environment=None, expected=None, reject=False, help_only=False):
            folder = root/name
            folder.mkdir()
            if settings is not None:
                (folder/'TwoPunctureinput.par').write_text(settings)
            env = clean_environment()
            env.update(environment or {})
            command = [str(executable), *([] if help_only else ['--check-options']), *options]
            process = subprocess.run(command, cwd=folder, env=env, capture_output=True, text=True, timeout=10)
            require(not any(text in process.stdout for text in ('Newton:', 'PROBE_RESULT ', 'Initial data is successfully produced')),
                    name + ': option check entered the initial-data solver')
            require(not (set(p.name for p in folder.iterdir()) - {'TwoPunctureinput.par'}),
                    name + ': option check created solver output')
            if reject:
                require(process.returncode == 2 and 'TP_OPTIONS_ERROR:' in process.stderr,
                        f'{name}: expected configuration error, got {process.returncode}: {process.stdout} {process.stderr}')
                fields = None
            elif help_only:
                require(process.returncode == 0 and '--backend' in process.stdout and '--preconditioner' in process.stdout,
                        name + ': missing help or unsuccessful exit')
                fields = None
            else:
                require(process.returncode == 0, f'{name}: exit {process.returncode}: {process.stderr}')
                lines = re.findall(r'^TP_OPTIONS (.+)$', process.stdout, re.M)
                require(len(lines) == 1, name + ': expected exactly one TP_OPTIONS record: ' + process.stdout)
                fields = dict(token.split('=', 1) for token in lines[0].split())
                require(fields.get('check_only') == '1', name + ': missing check-only confirmation')
                for key, value in (expected or {}).items():
                    require(fields.get(key) == value, f'{name}: {key}={fields.get(key)!r}, expected {value!r}')
            checks.append(dict(name=name, passed=True, returncode=process.returncode, resolved=fields))
            return fields

        defaults = invoke('defaults_no_input', expected=selections(source='default'))
        require(defaults.get('capabilities_mini') == '1', label + ': mini support not compiled')
        for feature in ('amg', 'relax', 'spectral'):
            require(defaults.get('capabilities_cuda_'+feature) == str(int(has_cuda)), label + ': unexpected CUDA capability ' + feature)
        invoke('help_no_input', ['--help'], help_only=True)
        invoke('legacy_environment', environment={
            'AMSS_TP_PRECONDITIONER':'relax', 'AMSS_TP_RELAX_BACKEND':'cpu', 'AMSS_TP_SPECTRAL_BACKEND':'cpu'},
            expected=selections('relax', source='environment'))
        invoke('parfile_overrides_environment', settings='ABE::TP_preconditioner = "relax"\nABE::TP_backend = cpu\nABE::TP_spectral_backend = "cpu"\n',
            environment={'AMSS_TP_PRECONDITIONER':'mini', 'AMSS_TP_AMG_BACKEND':'cuda', 'AMSS_TP_RELAX_BACKEND':'cuda', 'AMSS_TP_SPECTRAL_BACKEND':'cuda'},
            expected=selections('relax', source='parfile'))
        invoke('cli_overrides_file_and_environment',
            ['--preconditioner=mini', '--backend', 'cpu', '--spectral-backend=cpu'],
            settings='ABE::TP_preconditioner = relax\nABE::TP_backend = cuda\nABE::TP_spectral_backend = cuda\n',
            environment={'AMSS_TP_PRECONDITIONER':'relax', 'AMSS_TP_AMG_BACKEND':'cuda', 'AMSS_TP_RELAX_BACKEND':'cuda', 'AMSS_TP_SPECTRAL_BACKEND':'cuda'},
            expected=selections())
        invoke('mixed_independent_sources', ['--preconditioner', 'relax'],
            settings='ABE::TP_backend = cpu\n', environment={'AMSS_TP_SPECTRAL_BACKEND':'cpu'},
            expected=dict(selections('relax'), backend_source='parfile', spectral_source='environment'))
        invoke('explicit_cpu_relax', ['--preconditioner=relax', '--backend=cpu', '--spectral-backend=cpu'], expected=selections('relax'))
        invoke('legacy_mini_backend', environment={'AMSS_TP_AMG_BACKEND':'cpu'},
            expected=dict(selections(source='default'), backend_source='environment'))
        if has_cuda:
            invoke('cuda_mini', ['--preconditioner=mini', '--backend=cuda', '--spectral-backend=cuda'], expected=selections(backend='cuda', spectral='cuda'))
            invoke('cuda_relax', ['--preconditioner=relax', '--backend=cuda', '--spectral-backend=cuda'], expected=selections('relax', 'cuda', 'cuda'))
            invoke('backend_does_not_change_spectral', ['--backend=cuda'],
                expected=dict(selections(source='default'), backend='cuda', backend_source='cli'))
            invoke('cuda_parfile', settings='ABE::TP_preconditioner = mini\nABE::TP_backend = cuda\nABE::TP_spectral_backend = cuda\n',
                expected=selections(backend='cuda', spectral='cuda', source='parfile'))
        else:
            invoke('unavailable_cuda_amg', ['--backend=cuda'], reject=True)
            invoke('unavailable_cuda_relax', ['--preconditioner=relax', '--backend=cuda'], reject=True)
            invoke('unavailable_cuda_spectral', ['--spectral-backend=cuda'], reject=True)
        if defaults.get('capabilities_pardiso') == '1':
            invoke('available_pardiso', ['--preconditioner=pardiso', '--backend=cpu', '--spectral-backend=cpu'], expected=selections('pardiso'))
        else:
            invoke('unavailable_pardiso', ['--preconditioner=pardiso'], reject=True)
        for name, options in (
            ('unknown_option', ['--not-a-solver-option']),
            ('missing_value', ['--backend']),
            ('empty_value', ['--backend=']),
            ('invalid_backend', ['--backend=auto']),
            ('invalid_spectral_backend', ['--spectral-backend=float']),
            ('invalid_preconditioner', ['--preconditioner=other']),
            ('duplicate_option', ['--backend=cpu', '--backend=cpu']),
            ('duplicate_check', ['--check-options'])):
            invoke(name, options, reject=True)
        for name, settings in (
            ('invalid_file_even_if_overridden', 'ABE::TP_backend = auto\n'),
            ('duplicate_file_setting', 'ABE::TP_backend = cpu\nABE::TP_backend = cpu\n'),
            ('unknown_file_setting', 'ABE::TP_unknown = cpu\n')):
            invoke(name, ['--backend=cpu'], settings=settings, reject=True)
        invoke('invalid_legacy_environment', environment={'AMSS_TP_PRECONDITIONER':'unknown'}, reject=True)
    return dict(executable=str(executable), executable_sha256=digest(executable), checks=checks, passed=True)


def check_oracle_metadata(executable):
    executable = Path(executable).resolve(strict=True)
    params = dict(mp=-1, mm=-1, b=3, Mp=0.5 + 0.25/12, Mm=0.5 + 0.25/12,
                  admtol=1e-8, Newtontol=5e-12, nA=6, nB=6, nphi=4, Newtonmaxit=50)
    params.update((prefix+axis, 0) for prefix in ('P_plus', 'P_minus', 'S_plus', 'S_minus') for axis in 'xyz')
    physics = '\n'.join(f'ABE::{key} = {value:.17g}' for key, value in params.items())+'\n'
    checks = []
    with tempfile.TemporaryDirectory(prefix='tp_options_oracle_') as tmp:
        folder = Path(tmp); case = folder/'TwoPunctureinput.par'; field = folder/'Ansorg.psid'
        field.write_text('bhmass1 = 0.5\nbhmass2 = 0.5\ndata 6 6 4\n'+'0\n'*144)

        def run(name, metadata, reject=False):
            case.write_text(physics+metadata)
            if not reject:
                parsed = parse_case(case)
                require(all(parsed[key] == value for key, value in params.items()), name + ': solver metadata changed physics')
            process = subprocess.run([str(executable), str(case), str(field)], env=clean_environment(), capture_output=True, text=True, timeout=30)
            data = json.loads(process.stdout)
            require(process.returncode == (2 if reject else 0) and data.get('passed') is (not reject),
                    name + ': unexpected oracle result: ' + process.stdout + process.stderr)
            checks.append(dict(name=name, passed=True, returncode=process.returncode))
            return data

        reference = run('analytic_without_metadata', '')
        for preconditioner in ('mini', 'relax', 'pardiso'):
            metadata = f'ABE::TP_preconditioner = {preconditioner}\nABE::TP_backend = "cuda"\nABE::TP_spectral_backend = cpu\n'
            require(run('metadata_'+preconditioner, metadata) == reference, 'solver metadata changed original-operator oracle output')
        run('unknown_metadata_rejected', 'ABE::TP_unknown = cpu\n', True)
        run('duplicate_metadata_rejected', 'ABE::TP_backend = cpu\nABE::TP_backend = cuda\n', True)
        run('invalid_metadata_rejected', 'ABE::TP_backend = auto\n', True)
    return dict(executable=str(executable), executable_sha256=digest(executable), checks=checks, passed=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--cpu-exe', required=True)
    parser.add_argument('--cuda-exe')
    parser.add_argument('--oracle')
    parser.add_argument('--json', type=Path)
    args = parser.parse_args()
    result = dict(passed=False, check_only_boundary_verified=False, cuda_devices_hidden=True)
    try:
        result['cpu'] = check_binary(args.cpu_exe, 'CPU', False)
        if args.cuda_exe:
            result['cuda'] = check_binary(args.cuda_exe, 'CUDA', True)
        if args.oracle:
            result['oracle'] = check_oracle_metadata(args.oracle)
        result['check_only_boundary_verified'] = True
        result['passed'] = True
    except (AssertionError, OSError, ValueError, KeyError, subprocess.SubprocessError) as error:
        result['error'] = f'{type(error).__name__}: {error}'
    if args.json:
        write_json(args.json, result)
    print(json.dumps(result, indent=2, allow_nan=False))
    return 0 if result['passed'] else 1


if __name__ == '__main__':
    raise SystemExit(main())
