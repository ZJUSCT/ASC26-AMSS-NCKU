#!/usr/bin/env bash
# Build ONLY initial-data programs and the original-operator verifier.
set -euo pipefail
root=$(cd "$(dirname "$0")/../.." && pwd)
out=${TP_BUILD_DIR:-"$root/build/twopuncture"}
base=${TP_BASE_REF:-b9e45a1a72b61a4ea5f7ae22f69071d110891591}
mkdir -p "$out"/{baseline-src,baseline,mini,raw,oracle}
for file in TwoPunctures.C TwoPunctures.h TwoPunctureABE.C; do
    git -C "$root" show "$base:AMSS_NCKU_source/$file" > "$out/baseline-src/$file"
done
compiler=${CXX:-g++}
flags=(-std=c++14 -O3 -march=native -fno-strict-aliasing -fopenmp -Wno-deprecated -Dnewc -Dfortran3)
# The unmodified upstream header references MKL_INT even when MKL is disabled.
# int is its LP64 type; this define enables compilation without enabling Pardiso.
"$compiler" "${flags[@]}" -DMKL_INT=int "$out/baseline-src/TwoPunctureABE.C" \
    "$out/baseline-src/TwoPunctures.C" -o "$out/raw/TwoPunctureABE"
# Validation baseline changes ONLY serialized metadata precision, not arithmetic.
python3 "$root/tools/twopuncture/precision_baseline.py" "$out/baseline-src/TwoPunctures.C"
"$compiler" "${flags[@]}" -DMKL_INT=int "$out/baseline-src/TwoPunctureABE.C" \
    "$out/baseline-src/TwoPunctures.C" -o "$out/baseline/TwoPunctureABE"
src="$root/AMSS_NCKU_source"
"$compiler" "${flags[@]}" -DAMSS_ENABLE_MINIHYPRE \
    "$src/TwoPunctureABE.C" "$src/TwoPunctures.C" \
    "$src/MiniAMGPreconditioner.cpp" "$src/minihypre.cpp" -o "$out/mini/TwoPunctureABE"
"$compiler" "${flags[@]}" -DMKL_INT=int -I"$out/baseline-src" \
    "$root/tools/twopuncture/residual_oracle.cpp" "$out/baseline-src/TwoPunctures.C" \
    -o "$out/oracle/residual_oracle"
git -C "$root" rev-parse "$base" > "$out/baseline_commit.txt"
"$compiler" --version > "$out/compiler.txt"
printf '%s\n' "${flags[*]}" > "$out/compiler_flags.txt"
sha256sum "$out"/{raw,baseline,mini}/TwoPunctureABE "$out/oracle/residual_oracle" > "$out/binaries.sha256"
printf 'Initial-data binaries and verifier built in %s\n' "$out"
