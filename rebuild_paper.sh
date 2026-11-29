#!/usr/bin/env bash
# Only rebuild displays and the manuscript: no acoustic decoding, fitting or reference scoring.
set -euo pipefail
ROOT="$(cd "$(dirname "$0")" && pwd)"
PYTHON="${PYTHON:-python3}"
export PYTHONDONTWRITEBYTECODE=1
# The figure uses its frozen rendering epoch, preserving the original PDF figure bytes.
export SOURCE_DATE_EPOCH=1795564800 FORCE_SOURCE_DATE=1
"$PYTHON" "$ROOT/scripts/rebuild_tables.py"
"$PYTHON" "$ROOT/scripts/generate_figures.py"
"$PYTHON" "$ROOT/scripts/verify_trackA_numbers.py"
export SOURCE_DATE_EPOCH=1795968000
mkdir -p "$ROOT/build" "$ROOT/paper"
(cd "$ROOT/manuscript" && "${LATEXMK:-latexmk}" -pdf -usepretex='\pdftrailerid{}' -interaction=nonstopmode -halt-on-error -outdir=../build main.tex)
test "$(LC_ALL=C pdfinfo "$ROOT/build/main.pdf" | awk '/^Pages:/{print $2}')" = 6
"$PYTHON" "$ROOT/scripts/verify_figure1_fork.py" "$ROOT/build/main.pdf"
cp "$ROOT/build/main.pdf" "$ROOT/paper/main.pdf"
