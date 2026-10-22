#!/usr/bin/env python3
"""Test the Pardiso option adapter without linking MKL/CUDA or running a solve.

Compiles a header-only harness with HAVE_MKL_PARDISO, once with and once
without AMSS_ENABLE_CUDA_RELAX. All files and binaries live in a temporary
directory. Usage: python test_pardiso_options_adapter.py [--cxx g++]
"""
import argparse
import os
from pathlib import Path
import subprocess
import tempfile


HARNESS = r'''
#include "TpSolverOptions.h"
int main(int argc, char** argv) {
  try {
    amss_tp::SolverOptions options;
    options.parse_cli(argc, argv);
    options.read_parameter_options("TwoPunctureinput.par");
    options.resolve();
    options.install_environment();
    options.print(std::cout);
    const char* relax = std::getenv("AMSS_TP_RELAX_BACKEND");
    std::cout << "TP_ADAPTER_RELAX_BACKEND=" << (relax ? relax : "unset") << '\n';
    return 0;
  } catch (const std::exception& error) {
    std::cerr << "TP_OPTIONS_ERROR: " << error.what() << '\n';
    return 2;
  }
}
'''


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--cxx', default=os.environ.get('CXX', 'g++'))
    args = parser.parse_args()
    source = Path(__file__).resolve().parents[2] / 'AMSS_NCKU_source'
    count = 0
    with tempfile.TemporaryDirectory(prefix='tp_pardiso_adapter_') as temporary:
        root = Path(temporary)
        harness = root / 'adapter.cpp'
        harness.write_text(HARNESS)
        for cuda_relax in (False, True):
            executable = root / ('adapter_' + str(int(cuda_relax)) + ('.exe' if os.name == 'nt' else ''))
            command = [args.cxx, '-std=gnu++14', '-O0', '-DAMSS_ENABLE_MINIHYPRE',
                       '-DHAVE_MKL_PARDISO', '-I' + str(source), str(harness), '-o', str(executable)]
            if cuda_relax:
                command.insert(4, '-DAMSS_ENABLE_CUDA_RELAX')
            subprocess.run(command, check=True, capture_output=True, text=True)

            def check(name, options=(), settings='', legacy='cuda', expected='cpu', reject=False):
                nonlocal count
                case = root / (str(int(cuda_relax)) + '_' + name)
                case.mkdir()
                (case / 'TwoPunctureinput.par').write_text(settings)
                environment = {key: value for key, value in os.environ.items() if not key.startswith('AMSS_TP_')}
                environment.update(AMSS_TP_PARDISO='1', AMSS_TP_RELAX_BACKEND=legacy)
                result = subprocess.run([str(executable), '--check-options', *options], cwd=case,
                                        env=environment, capture_output=True, text=True, timeout=10)
                if reject:
                    assert result.returncode == 2 and 'TP_OPTIONS_ERROR:' in result.stderr, result.stdout + result.stderr
                else:
                    assert result.returncode == 0, result.stdout + result.stderr
                    assert 'preconditioner=pardiso backend=cpu ' in result.stdout, result.stdout
                    assert f'capabilities_cuda_relax={int(cuda_relax)} ' in result.stdout, result.stdout
                    assert f'TP_ADAPTER_RELAX_BACKEND={expected}\n' in result.stdout, result.stdout
                count += 1

            check('explicit_cli', ['--preconditioner=pardiso'])
            check('explicit_file', settings='ABE::TP_preconditioner = pardiso\n')
            check('explicit_cli_invalid_inactive_env', ['--preconditioner=pardiso'], legacy='invalid')
            check('explicit_file_invalid_inactive_env', settings='ABE::TP_preconditioner = pardiso\n', legacy='invalid')
            check('explicit_cpu_backend', ['--preconditioner=pardiso', '--backend=cpu'])
            check('reject_cuda_pardiso', ['--preconditioner=pardiso', '--backend=cuda'], reject=True)
            check('legacy_cpu_unchanged', legacy='cpu')
            check('legacy_cuda_unchanged', expected='cuda', reject=not cuda_relax)
            check('legacy_invalid_unchanged', legacy='invalid', reject=True)
    print(f'PARDISO_OPTIONS_ADAPTER_PASS checks={count} macro_variants=2 solver_runs=0')


if __name__ == '__main__':
    main()
