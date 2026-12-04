#!/bin/bash
# Item #6 spot check: 100 stratified T-I pairs x simple one-sentence prompt.
# Run from anywhere; paths are resolved relative to the repo root.
set -euo pipefail
ITEM_DIR="$(cd "$(dirname "$0")" && pwd)"
ROOT="$(cd "$ITEM_DIR/../.." && pwd)"
cd "$ROOT"

PY="$ITEM_DIR/.venv/bin/python"
[ -x "$PY" ] || { python3 -m venv "$ITEM_DIR/.venv"; "$ITEM_DIR/.venv/bin/pip" install -q -r "$ITEM_DIR/requirements.txt"; }

set -a; source "$ROOT/env"; set +a   # provides OPENAI_API_KEY

SAMPLE="$ITEM_DIR/data/spotcheck_100.tsv"
OUT="$ITEM_DIR/results/spotcheck_100"

[ -f "$SAMPLE" ] || "$PY" "$ITEM_DIR/code/01_sample_spotcheck.py" --out "$SAMPLE"
"$PY" "$ITEM_DIR/code/02_query_simple.py" --data "$SAMPLE" --out "$OUT" -w "${WORKERS:-20}"
"$PY" "$ITEM_DIR/code/03_compile.py" --sample "$SAMPLE" --out "$OUT" ${BILLED_USD:+--billed-usd "$BILLED_USD"}
