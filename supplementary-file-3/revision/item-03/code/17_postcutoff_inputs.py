"""Step 17 — inputs for the post-cutoff cohort (free): symlink the 6,819 item #5 GPT-5 outputs into inputs_postcutoff/.

3,412 come from result/citeline-latest-01222026/ (streaming, Dec 2025-Jan 2026) and 3,407 from
revision/item-05/results/full/raw/ (Batch API, Nov 2026); all use the manuscript prompt (query_pooled.py).
Then run the layers with ITEM03_COHORT=postcutoff (see README, "Post-cutoff cohort").
"""
import csv
from pathlib import Path

from common import PROJECT, ROOT

PAIRS = PROJECT / "revision" / "item-05" / "data" / "post_cutoff_pairs.tsv"
RAW5 = PROJECT / "revision" / "item-05" / "results" / "full" / "raw"
OUT = ROOT / "inputs_postcutoff"

OUT.mkdir(exist_ok=True)
n = {"streaming_2025": 0, "batch_2026": 0}
for r in csv.DictReader(open(PAIRS), delimiter="\t"):
    src = Path(r["existing_result"]) if r["existing_result"] else RAW5 / r["raw_name"]
    assert src.exists(), src
    dst = OUT / f"{r['uid']}.json"
    if dst.is_symlink() or dst.exists():
        dst.unlink()
    dst.symlink_to(src)
    n["streaming_2025" if r["existing_result"] else "batch_2026"] += 1
print(f"linked {sum(n.values())} outputs into {OUT}: {n}")
