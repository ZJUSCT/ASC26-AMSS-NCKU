#!/usr/bin/env bash
# Build CPU-only initial data: mini/MKL, direct/FFTW, optional CPU J cache.
# Never runs a resulting executable, a solver, an MPI job, or GPU work.
set -euo pipefail
root=$(cd "$(dirname "$0")/../.." && pwd)
src=$root/AMSS_NCKU_source
out=${TP_CPU_SPECTRAL_OUT_DIR:-$root/build/twopuncture/cpu-j-cache}
deps=${TP_FFTW_DEPS:-/tmp/nonsensei-tp-cpu-spectral-deps-20261022}
fftw_include=${TP_FFTW_INCLUDE:-$deps/include}
fftw_library=${TP_FFTW_LIBRARY:-/usr/lib/x86_64-linux-gnu/libfftw3.so.3}
mkl=${TP_MKL_ROOT:-/tmp/nonsensei-tp-mkl-20261022}
compiler=${CXX:-g++}
fail() { printf 'CPU spectral initial-data build: %s\n' "$*" >&2; exit 1; }
command -v "$compiler" >/dev/null || fail "missing C++ compiler $compiler"
for file in "$fftw_include/fftw3.h" "$fftw_library" "$mkl/include/mkl_pardiso.h"; do
    [[ -f $file ]] || fail "missing $file"
done
fftw_library=$(readlink -f "$fftw_library")
case $(basename "$fftw_library") in
    libfftw3.so*) ;;
    *) fail 'TP_FFTW_LIBRARY must be the serial, double-precision libfftw3.so library' ;;
esac
mkl_library=
for candidate in "$mkl"/lib/libmkl_rt.so "$mkl"/lib/libmkl_rt.so.3 "$mkl"/lib/libmkl_rt.so.2 "$mkl"/lib/intel64/libmkl_rt.so; do
    if [[ -f $candidate ]]; then mkl_library=$(readlink -f "$candidate"); break; fi
done
[[ -n $mkl_library ]] || fail 'libmkl_rt missing'
files=(TwoPunctureABE.C TwoPunctures.C TwoPunctures.h TpSolverOptions.h TpInterpolation.h
       TinyCoarseLU.h MiniAMGPreconditioner.cpp MiniAMGPreconditioner.h minihypre.cpp
       HYPRE.h HYPRE_IJ_mv.h HYPRE_parcsr_ls.h CpuSpectralTransforms.cpp CpuSpectralTransforms.h
       CpuJacobianCache.cpp CpuJacobianCache.h)
for file in "${files[@]}"; do [[ -f $src/$file ]] || fail "missing source $file"; done
test_source=$root/tools/twopuncture/test_cpu_spectral_transforms.cpp
[[ -f $test_source ]] || fail 'missing CPU spectral component source'
rap_test_source=$root/tools/twopuncture/test_amg_rap_spa.cpp
[[ -f $rap_test_source ]] || fail 'missing CPU RAP component source'
jacobian_test_source=$root/tools/twopuncture/test_cpu_jacobian.cpp
[[ -f $jacobian_test_source ]] || fail 'missing production CPU Jacobian component source'
binaries=(TwoPunctureABE test_cpu_spectral_transforms test_amg_rap_spa test_cpu_jacobian)
for binary in "${binaries[@]}"; do
    [[ ! -e $out/$binary ]] || fail "refusing to overwrite $out/$binary; choose a fresh TP_CPU_SPECTRAL_OUT_DIR"
done
export CUDA_VISIBLE_DEVICES=
mkdir -p "$out"
record=$(mktemp -d "$out/build-record-$(date -u +%Y%m%dT%H%M%SZ)-XXXXXX")
exec > >(tee "$record/build.log") 2>&1
run() { printf '%q ' "$@" | tee -a "$record/commands.txt"; printf '\n' | tee -a "$record/commands.txt"; "$@"; }
trap 'status=$?; printf "%s\n" "$status" > "$record/exit-status.txt"' EXIT
printf 'CPU build evidence: %s\n' "$record"
# Freeze exactly the translation units and quoted headers used by this build.
# Rebuilding never changes a previous record or reuses incompatible objects.
snapshot=$record/sources
mkdir "$snapshot"
for file in "${files[@]}"; do cp "$src/$file" "$snapshot/$file"; done
cp "$test_source" "$snapshot/test_cpu_spectral_transforms.cpp"
cp "$rap_test_source" "$snapshot/test_amg_rap_spa.cpp"
cp "$jacobian_test_source" "$snapshot/test_cpu_jacobian.cpp"
cp "$0" "$record/build_cpu_spectral.sh"
sha256sum "$snapshot"/* > "$record/sources.sha256"
sha256sum "$fftw_include/fftw3.h" "$fftw_library" "$mkl_library" \
    "$(readlink -f "$(command -v "$compiler")")" > "$record/dependencies-before.sha256"
if [[ -f $deps/fftw-dependency.json ]]; then
    cp "$deps/fftw-dependency.json" "$record/fftw-dependency.json"
fi
common_flags=(-std=c++17 -O3 -march=native -fno-strict-aliasing -fno-fast-math
              -fopenmp -pthread -Wno-deprecated -Dnewc -Dfortran3)
flags=("${common_flags[@]}"
       -DAMSS_ENABLE_MINIHYPRE -DHAVE_MKL_PARDISO -DAMSS_ENABLE_CPU_FFTW
       -DAMSS_ENABLE_CPU_JDV_CACHE
       -I"$fftw_include" -I"$mkl/include" -iquote "$snapshot")
links=("$fftw_library" -Wl,-rpath,"$(dirname "$fftw_library")"
       -Wl,--no-as-needed "$mkl_library" -Wl,-rpath,"$(dirname "$mkl_library")" -lpthread -lm -ldl)
objects=()
jacobian_objects=()
for unit in TwoPunctureABE.C TwoPunctures.C MiniAMGPreconditioner.cpp minihypre.cpp CpuSpectralTransforms.cpp CpuJacobianCache.cpp; do
    object=$record/${unit%.*}.o
    run "$compiler" "${flags[@]}" -MMD -MP -c "$snapshot/$unit" -o "$object"
    objects+=("$object")
    if [[ $unit != TwoPunctureABE.C ]]; then jacobian_objects+=("$object"); fi
done
run "$compiler" -fopenmp -pthread "${objects[@]}" "${links[@]}" -o "$record/TwoPunctureABE"
# Independent direct-formula reference checks use no floating-point contraction;
# their executable needs only serial FFTW and threads, not MKL or the solver.
run "$compiler" -std=c++17 -O3 -fno-fast-math -ffp-contract=off -pthread \
    -I"$fftw_include" -iquote "$snapshot" "$snapshot/test_cpu_spectral_transforms.cpp" \
    "$snapshot/CpuSpectralTransforms.cpp" "$fftw_library" \
    -Wl,-rpath,"$(dirname "$fftw_library")" -o "$record/test_cpu_spectral_transforms"
# This component includes minihypre.cpp itself; compile that translation unit
# exactly once, with the production CPU optimization flags and no vendor libs.
run "$compiler" "${common_flags[@]}" -DAMSS_ENABLE_MINIHYPRE -iquote "$snapshot" \
    -MMD -MP "$snapshot/test_amg_rap_spa.cpp" -o "$record/test_amg_rap_spa"
# Exercise both J paths in the real production class. Reuse the exact objects
# linked into TwoPunctureABE, excluding only its main entry point. The cache
# helper alone is not an adequate operator regression test.
run "$compiler" "${flags[@]}" -MMD -MP -c "$snapshot/test_cpu_jacobian.cpp" \
    -o "$record/test_cpu_jacobian.o"
run "$compiler" -fopenmp -pthread "$record/test_cpu_jacobian.o" \
    "${jacobian_objects[@]}" "${links[@]}" -o "$record/test_cpu_jacobian"
for binary in "${binaries[@]}"; do
    ldd "$record/$binary" > "$record/$binary.ldd.txt"
    ! grep -q 'not found' "$record/$binary.ldd.txt" || fail "$binary has unresolved shared libraries"
    ! grep -Ei 'lib(cuda|cudart|cufft|cublas|cusparse|cusolver|curand|mpi|HYPRE)' "$record/$binary.ldd.txt" \
        || fail "$binary links a forbidden CUDA/MPI/official HYPRE dependency"
    if [[ $binary == test_amg_rap_spa ]]; then
        ! grep -Ei 'lib(mkl|fftw)' "$record/$binary.ldd.txt" \
            || fail 'CPU RAP component unexpectedly links MKL or FFTW'
    else
        grep -q 'libfftw3.so' "$record/$binary.ldd.txt" || fail "$binary did not link serial FFTW"
    fi
    readelf -d "$record/$binary" > "$record/$binary.dynamic.txt"
done
grep -q 'libmkl_rt.so' "$record/TwoPunctureABE.ldd.txt" || fail 'production binary lacks MKL comparison backend'
sha256sum -c "$record/dependencies-before.sha256"
sha256sum -c "$record/sources.sha256"
"$compiler" --version > "$record/compiler.txt"
sha256sum "${binaries[@]/#/$record/}" > "$record/binaries.sha256"
python3 - "$record" "$fftw_include" "$fftw_library" "$mkl_library" <<'PY'
from pathlib import Path
import hashlib, json, sys
record, include, fftw, mkl = sys.argv[1:]
root = Path(record)
def identity(path):
    p = Path(path).resolve(strict=True)
    return dict(path=str(p), sha256=hashlib.sha256(p.read_bytes()).hexdigest())
manifest = dict(schema='cpu_spectral_build_v3', record=record, compiled=True,
    solver_executed=False, component_executed=False, gpu_executed=False,
    cuda_mpi_linkage=False, precision='FP64', selectors='AMSS_TP_CPU_TRANSFORM=direct|fftw',
    cpu_jacobian_cache=dict(compile_macro='AMSS_ENABLE_CPU_JDV_CACHE',
        runtime_selector='AMSS_TP_CPU_JDV_CACHE=0|1', default_enabled=False),
    preconditioners=['mini', 'pardiso'], fftw_header=identity(Path(include)/'fftw3.h'),
    fftw_library=identity(fftw), mkl_library=identity(mkl),
    rap_component=dict(source='test_amg_rap_spa.cpp', includes_shim_once=True,
                       production_cpu_flags=True, vendor_libraries=False, executed=False),
    jacobian_component=dict(source='test_cpu_jacobian.cpp', production_class=True,
        shared_production_objects=True, excludes_driver_main=True,
        production_cpu_flags=True, vendor_libraries=['serial FFTW', 'MKL'], executed=False),
    binaries={name:identity(root/name) for name in
              ['TwoPunctureABE','test_cpu_spectral_transforms','test_amg_rap_spa','test_cpu_jacobian']})
(root/'manifest.json').write_text(json.dumps(manifest, indent=2)+'\n')
PY
for binary in "${binaries[@]}"; do cp "$record/$binary" "$out/$binary"; done
sha256sum "${binaries[@]/#/$out/}" > "$out/binaries.sha256"
printf 'CPU_SPECTRAL_BUILD success=1 binary=%s evidence=%s executed=0\n' "$out/TwoPunctureABE" "$record"
