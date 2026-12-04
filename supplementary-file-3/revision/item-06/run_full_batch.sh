#!/bin/bash
# Item #6 full run: 13,022 T-I pairs x simple one-sentence prompt via the Batch API.
# Idempotent: re-running resumes from results/full_13k/batch_state.json (never resubmits finished pairs).
# caffeinate -i keeps the Mac from idle-sleeping while polling (closing the lid still sleeps it).
set -euo pipefail
ITEM_DIR="$(cd "$(dirname "$0")" && pwd)"
ROOT="$(cd "$ITEM_DIR/../.." && pwd)"
cd "$ROOT"
set -a; source "$ROOT/env"; set +a   # provides OPENAI_API_KEY

OUT="$ITEM_DIR/results/full_13k"
mkdir -p "$OUT"
caffeinate -i "$ITEM_DIR/.venv/bin/python" "$ITEM_DIR/code/04_batch.py" "${1:-run}" \
    --data data/pp_13k.tsv --out "$OUT" --chunk 3000 --poll 300 --max-rounds 3 --ceiling-usd 200 \
    2>&1 | tee -a "$OUT/batch_driver.log"
