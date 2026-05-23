#!/bin/bash
#
# Usage:  ./package.sh <ASC_account> <university>
#
# Builds the final ASC26 submission tree per README §7:
#
#   submission/ASC{Account}_{University}/
#   ├── Performance_Report_Card.md        (template — fill in by hand)
#   └── AMSS-NCKU_result/
#       ├── case1/{AMSS_NCKU_output, figure, case1.log}
#       ├── case2/...
#       ├── case3/...
#       ├── summary_out.txt
#       ├── code_modification_readme      (stub — expand before submitting)
#       └── source_code_and_modified_code_and_executables/
#           ├── AMSS_NCKU_source/         (modified C/CUDA/F90 tree, .o stripped)
#           ├── *.py *.sh                 (toolchain)
#           └── executables/ABEGPU_caseN  (from each per-case build cache)
#
# Pre-conditions: ./run.sh cuda all has been run; AMSS-NCKU_result/ is populated.

set -e

if [ $# -lt 2 ]; then
    echo "Usage: $0 <ASC_account> <university>"
    echo "Example: $0 ASC1234 NCKU"
    exit 1
fi

ACCOUNT="$1"
UNIV="$2"
ROOT="${ACCOUNT}_${UNIV}"

NFS_WORKDIR="$PWD"
RESULT_SRC="$NFS_WORKDIR/AMSS-NCKU_result"

# ---------- 0. Sanity ----------
if [ ! -d "$RESULT_SRC" ]; then
    echo "Error: $RESULT_SRC not found. Run ./run.sh cuda all first."
    exit 1
fi
miss=0
for c in case1 case2 case3; do
    for sub in AMSS_NCKU_output figure; do
        [ -d "$RESULT_SRC/$c/$sub" ] || { echo "Missing: $RESULT_SRC/$c/$sub"; miss=1; }
    done
    [ -f "$RESULT_SRC/$c/$c.log" ] || { echo "Missing: $RESULT_SRC/$c/$c.log"; miss=1; }
done
[ -f "$RESULT_SRC/summary_out.txt" ] || { echo "Missing: $RESULT_SRC/summary_out.txt"; miss=1; }
if [ "$miss" = 1 ]; then
    echo "Aborting; some case outputs missing. Re-run ./run.sh cuda all."
    exit 1
fi

# ---------- 0.5 Parse summary_out.txt + logs for correctness/perf numbers ----------
SUMMARY="$RESULT_SRC/summary_out.txt"

# Max RMS (percent) per case, from summary_out.txt
get_rms_pct() {
    grep -E "^case$1 Max RMS = " "$SUMMARY" 2>/dev/null | head -1 \
        | sed -E 's/^case[0-9]+ Max RMS = ([0-9.]+)%.*/\1/'
}
# Ham constraint max (first float in the constraint tuple) per case
get_h_max() {
    grep -E "^case$1 bssn_constraint max" "$SUMMARY" 2>/dev/null | head -1 \
        | grep -oE 'np\.float64\([0-9.]+\)' | head -1 \
        | sed -E 's/np\.float64\(([0-9.]+)\)/\1/'
}
# PASS iff Max RMS (in %) < 1.0 AND |H| max < 2.0, else FAIL; UNKNOWN if missing
verdict() {
    local rms="${1:-}" h="${2:-}"
    if [ -z "$rms" ] || [ -z "$h" ]; then echo UNKNOWN; return; fi
    awk -v r="$rms" -v h="$h" 'BEGIN { exit !(r+0 < 1.0 && h+0 < 2.0) }' \
        && echo PASS || echo FAIL
}
# MPI ranks: parse from Program.py's "The number of MPI processes ... = N" line
# in each case log. The mpirun command itself is launched via subprocess.Popen
# (shell=True) and is not echoed, so we use the Python-side print instead.
# Trailing `|| true` keeps the function set-e-safe when the pattern is missing.
get_mpi() {
    grep -oE "number of MPI processes[^=]*=[[:space:]]*[0-9]+" \
        "$RESULT_SRC/case$1/case$1.log" 2>/dev/null \
        | head -1 | grep -oE '[0-9]+$' || true
}
extract_cost() {
    grep -E "This Program Cost" "$1" 2>/dev/null | tail -1 \
        | sed -E 's/.*= *([0-9.]+) *Seconds.*/\1/'
}

case1_rms=$(get_rms_pct 1); case2_rms=$(get_rms_pct 2); case3_rms=$(get_rms_pct 3)
case1_h=$(get_h_max 1);     case2_h=$(get_h_max 2);     case3_h=$(get_h_max 3)
case1_v=$(verdict "$case1_rms" "$case1_h")
case2_v=$(verdict "$case2_rms" "$case2_h")
case3_v=$(verdict "$case3_rms" "$case3_h")
case1_mpi=$(get_mpi 1);     case2_mpi=$(get_mpi 2);     case3_mpi=$(get_mpi 3)
case1_t=$(extract_cost "$RESULT_SRC/case1/case1.log")
case2_t=$(extract_cost "$RESULT_SRC/case2/case2.log")
case3_t=$(extract_cost "$RESULT_SRC/case3/case3.log")

echo ">>> Parsed correctness + perf:"
printf "      case1   RMS=%s%%   |H|=%s   MPI=%s   t=%ss   %s\n" \
       "${case1_rms:-?}" "${case1_h:-?}" "${case1_mpi:-?}" "${case1_t:-?}" "$case1_v"
printf "      case2   RMS=%s%%   |H|=%s   MPI=%s   t=%ss   %s\n" \
       "${case2_rms:-?}" "${case2_h:-?}" "${case2_mpi:-?}" "${case2_t:-?}" "$case2_v"
printf "      case3   RMS=%s%%   |H|=%s   MPI=%s   t=%ss   %s\n" \
       "${case3_rms:-?}" "${case3_h:-?}" "${case3_mpi:-?}" "${case3_t:-?}" "$case3_v"
if [ "$case1_v" = "FAIL" ] || [ "$case2_v" = "FAIL" ] || [ "$case3_v" = "FAIL" ]; then
    echo "WARNING: one or more cases FAILED correctness — fix before submitting."
fi

# ---------- 1. Layout ----------
SUBM="$NFS_WORKDIR/submission/$ROOT"
echo ">>> Building submission at: $SUBM"
rm -rf "$SUBM"
mkdir -p "$SUBM/AMSS-NCKU_result"

# ---------- 2. Copy per-case results ----------
echo ">>> Copying per-case outputs"
for c in case1 case2 case3; do
    rsync -a "$RESULT_SRC/$c/" "$SUBM/AMSS-NCKU_result/$c/"
done
cp "$RESULT_SRC/summary_out.txt" "$SUBM/AMSS-NCKU_result/"

# ---------- 3. code_modification_readme ----------
# Source: workdir/code_modification_readme.md  (markdown, locally editable)
# Output: submission/.../AMSS-NCKU_result/code_modification_readme
#         (no .md extension per ASC26 README §7 — content is still markdown)
echo ">>> Installing code_modification_readme"
README_SRC="$NFS_WORKDIR/code_modification_readme.md"
# Back-compat: accept the legacy no-extension source name if the .md is absent
if [ ! -f "$README_SRC" ] && [ -f "$NFS_WORKDIR/code_modification_readme" ]; then
    README_SRC="$NFS_WORKDIR/code_modification_readme"
fi
if [ ! -f "$README_SRC" ]; then
    echo "ERROR: neither $NFS_WORKDIR/code_modification_readme.md nor"
    echo "       $NFS_WORKDIR/code_modification_readme found."
    echo "  Author the readme at the workdir root before running package.sh."
    exit 1
fi
README_DST="$SUBM/AMSS-NCKU_result/code_modification_readme"

# Substitute {{ASC_ACCOUNT}} / {{UNIVERSITY}} / correctness placeholders into
# the readme. Missing summary values become "N/A" so it's obvious in review.
sed \
    -e "s|{{ASC_ACCOUNT}}|${ACCOUNT}|g" \
    -e "s|{{UNIVERSITY}}|${UNIV}|g" \
    -e "s|{{CASE1_RMS_PCT}}|${case1_rms:-N/A}|g" \
    -e "s|{{CASE2_RMS_PCT}}|${case2_rms:-N/A}|g" \
    -e "s|{{CASE3_RMS_PCT}}|${case3_rms:-N/A}|g" \
    -e "s|{{CASE1_H_MAX}}|${case1_h:-N/A}|g" \
    -e "s|{{CASE2_H_MAX}}|${case2_h:-N/A}|g" \
    -e "s|{{CASE3_H_MAX}}|${case3_h:-N/A}|g" \
    -e "s|{{CASE1_VERDICT}}|${case1_v}|g" \
    -e "s|{{CASE2_VERDICT}}|${case2_v}|g" \
    -e "s|{{CASE3_VERDICT}}|${case3_v}|g" \
    "$README_SRC" > "$README_DST"
remaining=$(grep -cE '\{\{[A-Z0-9_]+\}\}' "$README_DST" 2>/dev/null) || remaining=0
if [ "${remaining:-0}" -gt 0 ]; then
    echo "    Warning: $remaining unsubstituted placeholders remain in the readme:"
    grep -nE '\{\{[A-Z0-9_]+\}\}' "$README_DST" | sed 's/^/      /'
else
    echo "    Substituted ASC account + correctness placeholders"
fi

# ---------- 4. source_code_and_modified_code_and_executables ----------
SRC_PKG="$SUBM/AMSS-NCKU_result/source_code_and_modified_code_and_executables"
mkdir -p "$SRC_PKG"

echo ">>> Copying modified source code (excluding build artifacts)"
rsync -a \
    --exclude='*.o' --exclude='*.d' --exclude='*.mod' \
    --exclude='ABE'  --exclude='ABEGPU' \
    --exclude='TwoPunctureABE' \
    --exclude='macrodef.h' --exclude='macrodef.fh' \
    --exclude='.deps/' \
    "$NFS_WORKDIR/AMSS_NCKU_source/" "$SRC_PKG/AMSS_NCKU_source/"

# Top-level toolchain (Python + the run driver)
for f in AMSS_NCKU_Program.py plot_xiaoqu.py plot_binary_data.py \
         plot_GW_strain_amplitude_xiaoqu.py plot_binary_data_test.py \
         BBH_orbit_parameter.py generate_macrodef.py makefile_and_run.py \
         setup.py print_information.py renew_puncture_parameter.py \
         generate_TwoPuncture_input.py derivative.py derivative_xiaoqu.py \
         numerical_grid.py check.py check_divergency.py check_hy.py \
         cal_RMS.py run.sh; do
    [ -f "$NFS_WORKDIR/$f" ] && cp "$NFS_WORKDIR/$f" "$SRC_PKG/"
done

# Per-case ABEGPU executables (from build cache; case1/case3 are bit-identical)
EXEC_DIR="$SRC_PKG/executables"
mkdir -p "$EXEC_DIR"
for cache in "$NFS_WORKDIR"/.build_cache_cuda_case*; do
    [ -d "$cache" ] || continue
    cname=$(basename "$cache" | sed 's/^.build_cache_cuda_//')
    if [ -f "$cache/ABEGPU" ]; then
        cp "$cache/ABEGPU" "$EXEC_DIR/ABEGPU_${cname}"
    fi
    if [ -f "$cache/TwoPunctureABE" ]; then
        cp "$cache/TwoPunctureABE" "$EXEC_DIR/TwoPunctureABE_${cname}"
    fi
done

cat > "$SRC_PKG/README.md" <<EOF
# Source + Executables

This bundle is the input to **code_modification_readme** (one directory up).

- \`AMSS_NCKU_source/\` — full modified C/CUDA/Fortran tree. Object files,
  \`.mod\` modules, the \`ABE/ABEGPU\` executable, and generated \`macrodef.*\`
  files are excluded; re-running \`./run.sh cuda all\` regenerates them.
- \`*.py\`, \`*.sh\` — Python and shell toolchain. \`AMSS_NCKU_Program.py\`,
  \`plot_xiaoqu.py\`, and \`run.sh\` carry visible modifications.
- \`executables/ABEGPU_case<N>\` — per-case GPU executable built on
  ${HOSTNAME:-(unknown host)}. case1 and case3 are bit-identical (both 4th-order
  FD), case2 differs (6th-order FD).
EOF

# ---------- 5. Performance Report Card ----------
echo ">>> Generating Performance Report Card (auto-filled from summary + logs)"

# Translate PASS/FAIL/UNKNOWN into the wording the rubric uses.
report_status() {
    case "$1" in
        PASS)    echo "passed";;
        FAIL)    echo "FAILED";;
        UNKNOWN) echo "unknown (verify manually)";;
        *)       echo "$1";;
    esac
}
NPROC_HOST=$(nproc 2>/dev/null || echo "?")

cat > "$SUBM/Performance_Report_Card.md" <<EOF
# ASC26 Performance Report Card

**ASC Account:** ${ACCOUNT}
**University:** ${UNIV}
**Application:** AMSS-NCKU (18 Points)

> Cores/MPI ranks recorded as <total_cores>/<mpi_processes>. MPI ranks below
> are read from each case's recorded mpirun command in the log; total cores
> is host-dependent (nproc on \`$(hostname 2>/dev/null || echo unknown)\` = ${NPROC_HOST}).
> The "Cores" half of each cell is left as \`_\` — fill in based on the actual
> physical / SMT core count you intend to claim.

| Workload Name | Case1 | Points | 4 |
|---|---|---|---|
| Cores/MPI ranks used | _/${case1_mpi:-?} | | |
| Performance (units: s) | ${case1_t:-???} | | |
| Constraint Violation Check | $(report_status "$case1_v") | | |
| Max RMS Results | ${case1_rms:-?}% | | |
| Workload Name | Case2 | Points | 5 |
| Cores/MPI ranks used | _/${case2_mpi:-?} | | |
| Performance (units: s) | ${case2_t:-???} | | |
| Constraint Violation Check | $(report_status "$case2_v") | | |
| Max RMS Results | ${case2_rms:-?}% | | |
| Workload Name | Case3 | Points | 9 |
| Cores/MPI ranks used | _/${case3_mpi:-?} | | |
| Performance (units: s) | ${case3_t:-???} | | |
| Constraint Violation Check | $(report_status "$case3_v") | | |
| Max RMS Results | ${case3_rms:-?}% | | |

## How the auto-filled numbers were derived

- **Performance**: \`grep "This Program Cost" AMSS-NCKU_result/case<N>/case<N>.log\`
- **MPI ranks**:  \`grep "number of MPI processes" AMSS-NCKU_result/case<N>/case<N>.log\`
- **RMS / Constraint**: parsed from AMSS-NCKU_result/summary_out.txt
  (verdict: passed iff Max RMS < 1% AND |Ham constraint| < 2)
- **Cores**: \`nproc\` on the run host; fill in the cell based on the
  cores you intend to claim (physical vs logical vs claimed-pinned).
EOF

# ---------- 6. Tarball ----------
echo ">>> Creating tarball"
cd "$NFS_WORKDIR/submission"
tar czf "${ROOT}.tar.gz" "$ROOT"
TARSZ=$(du -sh "${ROOT}.tar.gz" | cut -f1)

# ---------- 7. Summary ----------
cd "$NFS_WORKDIR"
echo
echo "=============================================="
echo " Submission package built"
echo "=============================================="
echo " Directory: $SUBM"
echo " Tarball:   $NFS_WORKDIR/submission/${ROOT}.tar.gz  ($TARSZ)"
echo
echo " Auto-filled per-case (from summary_out.txt + case<N>.log):"
printf "   case1: RMS=%s%%  |H|=%s  MPI=%s  t=%ss  %s\n" \
       "${case1_rms:-?}" "${case1_h:-?}" "${case1_mpi:-?}" "${case1_t:-?}" "$case1_v"
printf "   case2: RMS=%s%%  |H|=%s  MPI=%s  t=%ss  %s\n" \
       "${case2_rms:-?}" "${case2_h:-?}" "${case2_mpi:-?}" "${case2_t:-?}" "$case2_v"
printf "   case3: RMS=%s%%  |H|=%s  MPI=%s  t=%ss  %s\n" \
       "${case3_rms:-?}" "${case3_h:-?}" "${case3_mpi:-?}" "${case3_t:-?}" "$case3_v"
echo
echo " >>> ACTION REQUIRED BEFORE SUBMITTING <<<"
echo "   1. Review: $SUBM/AMSS-NCKU_result/code_modification_readme"
echo "              (placeholders substituted; verify §8 source-mod accuracy)"
echo "   2. Edit:   $SUBM/Performance_Report_Card.md"
echo "              (fill in the Cores half of each Cores/MPI cell)"
echo
