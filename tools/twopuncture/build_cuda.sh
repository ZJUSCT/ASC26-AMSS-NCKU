#!/usr/bin/env bash
# Build only the optional FP64 CUDA initial-data solver and component checks.
# TP_CUDA_TESTS=0 builds just the solver; otherwise run build.sh first to prepare
# the unmodified baseline used by component checks. No binary is run here.
# CUDA_HOME (or CUDA_DIR), NVCC, CXX, TP_CUDA_ARCH (default 80), and
# TP_CUDA_LIB_DIR may override the detected toolkit/compiler configuration.
# Optional TP_MKL_ROOT adds the existing CPU Pardiso preconditioner to this
# same executable for controlled comparisons; it never selects Pardiso by default.
set -euo pipefail
root=$(cd "$(dirname "$0")/../.." && pwd)
out=${TP_BUILD_DIR:-"$root/build/twopuncture"}
cuda_out=${TP_CUDA_OUT_DIR:-"$out/cuda"}
src="$root/AMSS_NCKU_source"
compiler=${CXX:-g++}
arch=${TP_CUDA_ARCH:-${CUDA_COMPUTE_CAPABILITY:-80}}
arch=${arch#sm_}
build_tests=${TP_CUDA_TESTS:-1}
fail() { printf 'CUDA initial-data build: %s\n' "$*" >&2; exit 1; }
[[ "$arch" =~ ^[0-9]+[a-z]?$ ]] || fail "invalid TP_CUDA_ARCH '$arch' (expected e.g. 80 or 90a)"
[[ "$build_tests" == 0 || "$build_tests" == 1 ]] || fail 'TP_CUDA_TESTS must be 0 or 1'
command -v "$compiler" >/dev/null 2>&1 || fail "C++ compiler '$compiler' was not found; set CXX"
cuda=${CUDA_HOME:-${CUDA_DIR:-}}
nvcc=${NVCC:-}
if [[ -z "$nvcc" ]]; then
    if [[ -n "$cuda" ]]; then
        nvcc="$cuda/bin/nvcc"
    else
        nvcc=$(command -v nvcc || true)
        [[ -n "$nvcc" ]] || nvcc=/usr/local/cuda/bin/nvcc
    fi
fi
nvcc_path=$(command -v "$nvcc" || true)
[[ -n "$nvcc_path" && -x "$nvcc_path" ]] || fail "nvcc '$nvcc' was not found; load CUDA or set CUDA_HOME/NVCC"
nvcc=$nvcc_path
if [[ -z "$cuda" ]]; then
    cuda=$(cd "$(dirname "$(readlink -f "$nvcc")")/.." && pwd)
fi
cuda_lib=${TP_CUDA_LIB_DIR:-}
if [[ -z "$cuda_lib" ]]; then
    for candidate in "$cuda/targets/$(uname -m)-linux/lib" "$cuda/lib64" "$cuda/lib"; do
        if [[ -e "$candidate/libcudart.so" ]]; then
            cuda_lib=$candidate
            break
        fi
    done
fi
[[ -n "$cuda_lib" && -e "$cuda_lib/libcudart.so" ]] || fail "libcudart.so was not found under '$cuda'; set TP_CUDA_LIB_DIR"
if [[ "$build_tests" == 1 ]]; then
    for file in TwoPunctures.C TwoPunctures.h; do
        [[ -f "$out/baseline-src/$file" ]] || fail "missing '$out/baseline-src/$file'; run tools/twopuncture/build.sh first, or set TP_CUDA_TESTS=0"
    done
fi
# Always rebuild in a dedicated directory: CPU objects have incompatible class
# layouts when the CUDA feature macros change and must never be reused.
mkdir -p "$cuda_out"
flags=(-std=c++14 -O3 -march=native -fno-strict-aliasing -fopenmp -Wno-deprecated -Dnewc -Dfortran3)
cuda_flags=(-std=c++14 -O3 --fmad=false "-arch=sm_$arch" -lineinfo -ccbin "$compiler")
defs=(-DAMSS_ENABLE_MINIHYPRE -DAMSS_ENABLE_CUDA_AMG -DAMSS_ENABLE_CUDA_SPECTRAL -DAMSS_ENABLE_CUDA_RELAX)
links=(-L"$cuda_lib" -Wl,-rpath,"$cuda_lib" -lcudart)
if [[ -n "${TP_MKL_ROOT:-}" ]]; then
    mkl="$TP_MKL_ROOT"
    [[ -f "$mkl/include/mkl_pardiso.h" ]] || fail "missing MKL headers under '$mkl/include'"
    mkl_library=
    for candidate in "$mkl"/lib/libmkl_rt.so "$mkl"/lib/libmkl_rt.so.3 "$mkl"/lib/libmkl_rt.so.2 "$mkl"/lib/intel64/libmkl_rt.so; do
        if [[ -f "$candidate" ]]; then mkl_library=$candidate; break; fi
    done
    [[ -n "$mkl_library" ]] || fail "missing libmkl_rt under '$mkl/lib'"
    mkl_lib_dir=$(dirname "$mkl_library")
    flags+=(-I"$mkl/include")
    defs+=(-DHAVE_MKL_PARDISO)
    links+=(-L"$mkl_lib_dir" -Wl,-rpath,"$mkl_lib_dir" -Wl,--no-as-needed "$mkl_library" -lpthread -lm -ldl)
fi
for unit in MiniAMGCuda CudaSpectral CudaRelax; do
    "$nvcc" "${cuda_flags[@]}" -c "$src/$unit.cu" -o "$cuda_out/$unit.o"
done
"$compiler" "${flags[@]}" "${defs[@]}" "$src/TwoPunctureABE.C" "$src/TwoPunctures.C" \
    "$src/MiniAMGPreconditioner.cpp" "$src/minihypre.cpp" \
    "$cuda_out/MiniAMGCuda.o" "$cuda_out/CudaSpectral.o" "$cuda_out/CudaRelax.o" "${links[@]}" -o "$cuda_out/TwoPunctureABE"
binaries=("$cuda_out/TwoPunctureABE")
if [[ "$build_tests" == 1 ]]; then
# Compare primitive arithmetic with the same no-contraction policy on both sides.
# Production baseline/oracle retain their original -march=native flags.
"$compiler" "${flags[@]}" -ffp-contract=off -DMKL_INT=int -I"$out/baseline-src" -I"$src" \
    "$root/tools/twopuncture/test_cuda_spectral.cpp" "$out/baseline-src/TwoPunctures.C" \
    "$cuda_out/CudaSpectral.o" "${links[@]}" -o "$cuda_out/test_cuda_spectral"
"$compiler" "${flags[@]}" -ffp-contract=off -DMKL_INT=int -I"$out/baseline-src" -I"$src" -I"$cuda/include" \
    "$root/tools/twopuncture/test_cuda_jacobian.cpp" "$out/baseline-src/TwoPunctures.C" \
    "$cuda_out/CudaSpectral.o" "${links[@]}" -o "$cuda_out/test_cuda_jacobian"
"$compiler" "${flags[@]}" "${defs[@]}" -I"$src" \
    "$root/tools/twopuncture/test_gpu_jdv_integration.cpp" "$src/TwoPunctures.C" \
    "$src/MiniAMGPreconditioner.cpp" "$src/minihypre.cpp" \
    "$cuda_out/MiniAMGCuda.o" "$cuda_out/CudaSpectral.o" "$cuda_out/CudaRelax.o" \
    "${links[@]}" -o "$cuda_out/test_gpu_jdv_integration"
"$compiler" "${flags[@]}" -ffp-contract=off -DMKL_INT=int -I"$out/baseline-src" -I"$src" \
    "$root/tools/twopuncture/test_cuda_relax.cpp" "$out/baseline-src/TwoPunctures.C" \
    "$cuda_out/CudaRelax.o" "${links[@]}" -o "$cuda_out/test_cuda_relax"
"$compiler" "${flags[@]}" -I"$src" "$root/tools/twopuncture/test_cuda_amg.cpp" \
    "$cuda_out/MiniAMGCuda.o" "${links[@]}" -o "$cuda_out/test_cuda_amg"
"$compiler" "${flags[@]}" "${defs[@]}" -I"$src" "$root/tools/twopuncture/test_amg_lifecycle.cpp" \
    "$src/MiniAMGPreconditioner.cpp" "$src/minihypre.cpp" \
    "$cuda_out/MiniAMGCuda.o" "${links[@]}" -o "$cuda_out/test_amg_lifecycle"
"$compiler" "${flags[@]}" -I"$src" "$root/tools/twopuncture/test_cpu_parallel_amg.cpp" \
    "$src/minihypre.cpp" -o "$cuda_out/test_cpu_parallel_amg"
"$compiler" "${flags[@]}" -I"$src" "$root/tools/twopuncture/test_amg_refresh.cpp" \
    "$src/minihypre.cpp" "$src/MiniAMGPreconditioner.cpp" -o "$cuda_out/test_amg_refresh"
"$compiler" "${flags[@]}" -ffp-contract=off -DMKL_INT=int -I"$out/baseline-src" -I"$src" \
    "$root/tools/twopuncture/test_interpolation.cpp" "$out/baseline-src/TwoPunctures.C" \
    -o "$cuda_out/test_interpolation"
    binaries+=("$cuda_out/test_cuda_spectral" "$cuda_out/test_cuda_jacobian" "$cuda_out/test_gpu_jdv_integration" "$cuda_out/test_cuda_relax"
               "$cuda_out/test_cuda_amg" "$cuda_out/test_amg_lifecycle"
               "$cuda_out/test_cpu_parallel_amg" "$cuda_out/test_amg_refresh" "$cuda_out/test_interpolation")
fi
"$nvcc" --version > "$cuda_out/compiler.txt"
"$compiler" --version > "$cuda_out/host_compiler.txt"
printf '%s\n' "${cuda_flags[*]}" "${flags[*]} ${defs[*]}" "${links[*]}" > "$cuda_out/compiler_flags.txt"
sha256sum "${binaries[@]}" > "$cuda_out/binaries.sha256"
printf 'CUDA initial-data solver built at %s (component tests: %s)\n' "$cuda_out/TwoPunctureABE" "$build_tests"
