"""
Draw the 100-pair spot-check sample from the 13,022 T-I pairs.

Stratified by the primary GPT-5 (pooled) verdict, 20 pairs per level, fixed seed.
Simple random sampling would yield only ~9 supported pairs (8.6% prevalence),
which is too few to judge agreement on the clinically relevant end. Cost
extrapolation re-weights by stratum size (see 03_compile.py).

Usage (from repo root):
  revision/item-06/.venv/bin/python revision/item-06/code/01_sample_spotcheck.py
"""
import argparse
from pathlib import Path

import pandas as pd

ap = argparse.ArgumentParser()
ap.add_argument("--pairs", default="data/pp_13k.tsv")
ap.add_argument("--pooled", default="result-compiled/openai-pooled.tsv")
ap.add_argument("--per-stratum", type=int, default=20)
ap.add_argument("--seed", type=int, default=20261118)
ap.add_argument("--out", default="revision/item-06/data/spotcheck_100.tsv")
args = ap.parse_args()

pp = pd.read_csv(args.pairs, sep="\t", usecols=["uid", "gene", "indication_mesh_id", "indication_mesh_term"])
pooled = pd.read_csv(args.pooled, sep="\t", usecols=["file_name", "verdict", "ICES"])
pooled = pooled.rename(columns={"file_name": "uid", "verdict": "pooled_verdict", "ICES": "pooled_ICES"})

df = pp.merge(pooled, on="uid", how="left", validate="one_to_one")
assert df["pooled_verdict"].notna().all(), "some pairs lack a pooled verdict"

sample = (
    df.groupby("pooled_verdict")
      .sample(n=args.per_stratum, random_state=args.seed)
      .sort_values(["pooled_verdict", "uid"])
      .reset_index(drop=True)
)
strata = df["pooled_verdict"].value_counts().rename("stratum_N")
sample = sample.merge(strata, left_on="pooled_verdict", right_index=True)

Path(args.out).parent.mkdir(parents=True, exist_ok=True)
sample.to_csv(args.out, sep="\t", index=False)
print(f"wrote {len(sample)} pairs -> {args.out}")
print(sample["pooled_verdict"].value_counts())
