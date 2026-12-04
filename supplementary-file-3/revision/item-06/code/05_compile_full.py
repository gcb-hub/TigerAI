"""
Compile the full 13,022-pair simple-prompt run (raw JSONs written by 04_batch.py) into one TSV.

Output: <out>/simple-prompt-13k.tsv
  uid, gene, indication, mesh, simple_answer, simple_supported, input/output/reasoning tokens, batch_name
plus <out>/compile_summary.json (counts, tokens, estimated spend).

Usage (from repo root):
  revision/item-06/.venv/bin/python revision/item-06/code/05_compile_full.py \
      --out revision/item-06/results/full_13k
"""
import argparse
import json
import sys
from pathlib import Path

import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parent))
from simple_prompt import OPTIONS, SUPPORTED_LEVELS  # noqa: E402

ap = argparse.ArgumentParser()
ap.add_argument("--data", default="data/pp_13k.tsv")
ap.add_argument("--out", required=True)
ap.add_argument("--spot-billed-usd", type=float, default=2.45)
ap.add_argument("--spot-cost-units", type=float, default=241948 + 8791 / 8)
args = ap.parse_args()
out = Path(args.out)

pp = pd.read_csv(args.data, sep="\t", usecols=["uid", "gene", "indication_mesh_id", "indication_mesh_term"])
rows = []
for r in pp.itertuples():
    f = out / "raw" / f"{r.gene}-{r.indication_mesh_id}.json"
    rec = dict(uid=r.uid, gene=r.gene, indication=r.indication_mesh_term, mesh=r.indication_mesh_id)
    if f.exists():
        d = json.loads(f.read_text())
        resp = d["response"]
        txt = "".join(c.get("text", "") for o in resp.get("output", []) if o.get("type") == "message"
                      for c in o.get("content", []) if c.get("type") == "output_text")
        u = resp.get("usage") or {}
        rec.update(simple_answer=json.loads(txt)["answer"], model=resp.get("model"),
                   in_tok=u.get("input_tokens"), out_tok=u.get("output_tokens"),
                   reason_tok=(u.get("output_tokens_details") or {}).get("reasoning_tokens"),
                   batch_name=d["metadata"].get("batch_name"))
    rows.append(rec)
df = pd.DataFrame(rows)
df["simple_supported"] = df["simple_answer"].isin(SUPPORTED_LEVELS).astype(object).where(df["simple_answer"].notna())
df.to_csv(out / "simple-prompt-13k.tsv", sep="\t", index=False)

ok = df[df.simple_answer.notna()]
usd_per_unit_batch = args.spot_billed_usd / args.spot_cost_units / 2
S = dict(
    n_pairs=len(df), n_answered=len(ok), n_missing=int(df.simple_answer.isna().sum()),
    models=sorted(ok.model.dropna().unique().tolist()),
    answers=ok.simple_answer.value_counts().reindex(OPTIONS, fill_value=0).to_dict(),
    n_supported=int(ok.simple_supported.sum()),
    tokens=dict(input=int(ok.in_tok.sum()), output=int(ok.out_tok.sum()), reasoning=int(ok.reason_tok.sum())),
    est_spend_usd_batch=round((ok.in_tok.sum() / 8 + ok.out_tok.sum()) * usd_per_unit_batch, 2),
)
(out / "compile_summary.json").write_text(json.dumps(S, indent=2))
print(json.dumps(S, indent=2))
