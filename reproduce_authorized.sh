#!/usr/bin/env bash
set -euo pipefail
if [[ $# != 3 || $1 != --fit ]]; then
  echo 'Usage: reproduce_authorized.sh --fit AUTHORIZED_ORIGINAL_CSV NEW_PRIVATE_OUTPUT_DIRECTORY' >&2
  exit 2
fi
repo="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd -P)"
python_exec="${FERRITE_PYTHON:-python}"
export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 MPLBACKEND=Agg PYTHONDONTWRITEBYTECODE=1
export FERRITE_INPUT="$(realpath -e -- "$2")"
expected=d843d4018db7dbdb763af87a7fc16a629eb7386e49d25b7c947e623a5be27ea1
actual="$(sha256sum < "$FERRITE_INPUT")"
if [[ ${actual%% *} != "$expected" ]]; then
  echo 'Input does not match the checksum of the original archive.' >&2
  exit 2
fi
destination="$(realpath -m -- "$3")"
case "$destination/" in
  "$repo/"*) echo 'Use a private output directory outside this repository.' >&2; exit 2 ;;
esac
umask 077
mkdir -- "$destination"
export FERRITE_ARCHIVE="$destination/archived"
export FERRITE_OUTPUT="$destination/tables"
export MPLCONFIGDIR="$destination/matplotlib"
mkdir -- "$FERRITE_ARCHIVE" "$FERRITE_OUTPUT" "$destination/figures"
"$python_exec" "$repo/workflow/validate.py" "$FERRITE_INPUT" "$FERRITE_ARCHIVE"
"$python_exec" "$repo/workflow/stability.py" "$FERRITE_INPUT" "$FERRITE_ARCHIVE"
"$python_exec" "$repo/workflow/match_sensitivity.py" "$FERRITE_ARCHIVE"
"$python_exec" "$repo/workflow/analyze.py"
"$python_exec" "$repo/workflow/summarize.py"
"$python_exec" "$repo/workflow/check_tolerance.py"
"$python_exec" "$repo/workflow/figures.py" "$FERRITE_ARCHIVE" "$destination/archived_figures"
