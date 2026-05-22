#!/usr/bin/env bash
set -euo pipefail

# Defaults
GOLDEN_DIR="golden"
TARGET_DIR="GW150914"
SCRIPT="check.py"

usage() {
    cat <<EOF
Usage: $0 [OPTIONS]

Options:
  -g, --golden DIR      Baseline/golden directory  (default: golden)
  -t, --target DIR      Directory to validate      (default: GW150914)
  -s, --script SCRIPT   Python script to use        (default: check.py)
                          Supported: check.py, check_hy.py
  -h, --help            Show this help message

Examples:
  $0                                          # all defaults
  $0 -g golden_old -t GW150914_new           # custom dirs
  $0 -s check_hy.py                           # use check_hy.py
  $0 -g baseline -t optimized -s check_hy.py  # all custom
EOF
}

while [[ $# -gt 0 ]]; do
    case "$1" in
        -g|--golden)  GOLDEN_DIR="$2"; shift 2 ;;
        -t|--target)  TARGET_DIR="$2"; shift 2 ;;
        -s|--script)  SCRIPT="$2";     shift 2 ;;
        -h|--help)    usage; exit 0 ;;
        *)            echo "Unknown option: $1"; usage; exit 1 ;;
    esac
done

SCRIPT_DIR="$(cd "$(dirname "$0")" && pwd)"
PY_SCRIPT="${SCRIPT_DIR}/${SCRIPT}"

if [[ ! -f "$PY_SCRIPT" ]]; then
    echo "Error: Python script not found: $PY_SCRIPT"
    exit 1
fi

echo "Script:   $SCRIPT"
echo "Golden:   $GOLDEN_DIR"
echo "Target:   $TARGET_DIR"
echo "---"

cp "$TARGET_DIR/AMSS_NCKU_output/binary_output/bssn_BH.dat" "$TARGET_DIR/AMSS_NCKU_output/" || true

python3 "$PY_SCRIPT" "$GOLDEN_DIR" "$TARGET_DIR"
