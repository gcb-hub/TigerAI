#!/bin/bash
# Item #5: GPT-5 ICES (manuscript prompt, code-zz/code/query_pooled.py) on post-cutoff T-I pairs via the Batch API.
#   run_batch.sh pilot [run|status]   # 50 new pairs + 2 controls, ceiling $10 (first pilot used V21 by mistake: results/pilot_V21_discarded)
#   run_batch.sh full  [run|status]   # the 3,407 pairs without an existing result (billed)
# Idempotent: re-running resumes from results/<stage>/batch_state.json.
set -euo pipefail
ITEM_DIR="$(cd "$(dirname "$0")" && pwd)"
ROOT="$(cd "$ITEM_DIR/../.." && pwd)"
cd "$ITEM_DIR"
set -a; source "$ROOT/env"; set +a   # provides OPENAI_API_KEY

STAGE="${1:?pilot or full}"; CMD="${2:-run}"
case "$STAGE" in
  pilot) ARGS=(--data data/pilot.tsv --ceiling-usd 10) ;;
  full)  ARGS=(--data data/post_cutoff_pairs.tsv --only-missing --ceiling-usd 300) ;;
  *) echo "unknown stage $STAGE"; exit 1 ;;
esac
OUT="results/$STAGE"; mkdir -p "$OUT"
caffeinate -i .venv/bin/python code/02_batch.py "$CMD" "${ARGS[@]}" --out "$OUT" 2>&1 | tee -a "$OUT/batch_driver.log"
