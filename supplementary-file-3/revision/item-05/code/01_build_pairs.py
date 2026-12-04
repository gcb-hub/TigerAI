"""
Item #5 -- build the post-cutoff pair table and the pilot sample.

Input : pg-1 pipeline output (Citeline snapshot 2026-11-18), pairs whose outcome falls after the
        GPT-5 knowledge cutoff (1 Oct 2024) and that are not in pp_13k:
        citeline-11182026-TI-after-202410-new-only.tsv (6,819 gene-MeSH pairs)
Output: data/post_cutoff_pairs.tsv  -- one row per pair; `existing_result` points at a GPT-5 ICES
        result from the Dec 2025 / Jan 2026 runs (same manuscript prompt, query_pooled.py) when one exists
        data/pilot.tsv              -- PILOT_N random pairs without a result + N_CONTROL pairs that
        already have one (to check the batch request reproduces the original input token count)
"""
import argparse
from pathlib import Path

import pandas as pd

ITEM = Path(__file__).resolve().parents[1]
ROOT = ITEM.parents[1]
SRC = Path("../pg-1/data/processed/citeline-11182026/"
           "citeline-11182026-TI-after-202410-new-only.tsv")
EXISTING = ROOT / "result" / "citeline-latest-01222026"   # superset of result/citeline-latest
SEED = 20261118


def safe(s):
    return "".join(c for c in s if c.isalnum() or c in "-_")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--pilot-n", type=int, default=50)
    ap.add_argument("--n-control", type=int, default=2)
    a = ap.parse_args()

    d = pd.read_csv(SRC, sep="\t")
    d = d.rename(columns={"Gene": "gene", "MeSH ID": "indication_mesh_id", "MeSH Term": "indication_mesh_term"})
    d.insert(0, "uid", d.gene + "-" + d.indication_mesh_id)
    assert d.uid.is_unique and len(d) == 6819
    d["raw_name"] = [f"{safe(g)}-{safe(m)}.json" for g, m in zip(d.gene, d.indication_mesh_id)]
    d["existing_result"] = [str(EXISTING / n) if (EXISTING / n).exists() else "" for n in d.raw_name]
    (ITEM / "data").mkdir(exist_ok=True)
    d.to_csv(ITEM / "data" / "post_cutoff_pairs.tsv", sep="\t", index=False)

    have = d[d.existing_result != ""]
    miss = d[d.existing_result == ""]
    print(f"pairs {len(d)} | with existing result {len(have)} | to query {len(miss)}")

    pilot = pd.concat([miss.sample(a.pilot_n, random_state=SEED).assign(pilot_role="new"),
                       have.sample(a.n_control, random_state=SEED).assign(pilot_role="control")])
    pilot.to_csv(ITEM / "data" / "pilot.tsv", sep="\t", index=False)
    print(f"pilot: {a.pilot_n} new + {a.n_control} controls -> data/pilot.tsv")
    print(pilot["Highest Status Reached"].value_counts().to_string())


if __name__ == "__main__":
    main()
