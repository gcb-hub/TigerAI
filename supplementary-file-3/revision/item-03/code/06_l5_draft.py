"""Step 6 — L5 score adjudication, DRAFT rules (free; no LLM). Scores can only go down; every change gets a reason.

Rules (v0 draft, for discussion):
  C1  HGC cap     no human-genetics (HGC) claim is backed      -> HGC  <= 3.0
  C2  ICES cap    no HGC claim is backed                        -> ICES <= 3.9  (cannot be Strong / Very Strong)
      'backed' = >=1 HGC claim whose cited record's disease matches the indication (L4, Minikel sim >= 0.8)
                 or whose cited database holds a matching record for the target gene (L3, Open Targets)
  C3  FUNC cap    every FUNC_ANIMAL reference failed L2 (another gene / not found / off-topic / not a record)
                  and none is backed                            -> FUNC_ANIMAL <= 2.0
  C4  (pending)   L1 LLM confirms a different condition was assessed -> invalid in the main analysis
Variants:
  A  caps apply to outputs whose HGC citations were checked and none matched   (main proposal)
  B  A + outputs with no checkable HGC citation at all                         (stricter)
  S  A, but L3 matches that relied on an ontology-ancestor mapping don't count (sensitivity)
Writes results/L5_draft.tsv (one row per pair x run).
"""
import csv
import sys
from collections import defaultdict

import pandas as pd

from common import RESULTS

R = lambda f: pd.read_csv(RESULTS / f, sep="\t", dtype=str, keep_default_na=False)
BANDS = [(5.0, "Very Strong"), (4.0, "Strong"), (3.0, "Moderate"), (2.0, "Weak"), (0.0, "Insufficient")]


def band(x):
    return next(n for lo, n in BANDS if x >= lo)


def main():
    out, l2, l3, l4 = R("outputs.tsv"), R("L2_refs.tsv"), R("L3_refs.tsv"), R("L4_claims.tsv")
    l4_match = set(l4[l4.relevance == "matches_indication"].claim_id)
    l3_match = set(l3[l3.L3_label == "db_supports_indication"].claim_id)
    l3_match_strict = set(l3[(l3.L3_label == "db_supports_indication") &
                             ~l3.mesh_via.str.startswith("ancestor")].claim_id)
    l3_checked = set(l3.claim_id)
    l4_checked = set(l4[l4.relevance.isin(["matches_indication", "related_disease_below_cutoff"])].claim_id)

    # per claim: did every reference fail L2?
    fail = l2.gene_relation.isin(["other_gene", "related_gene"]) | l2.status.isin(
        ["not_found", "not_a_record", "no_citation"]) | (l2.topic == "off_topic")
    claim_all_fail = (l2.assign(f=fail).groupby("claim_id").f.all())

    sec = defaultdict(lambda: defaultdict(list))
    for c in l4.itertuples():
        sec[(c.pair, c.run)][c.section].append(c.claim_id)

    rows = []
    for o in out.itertuples():
        k = (o.pair, o.run)
        s = {x: float(getattr(o, x)) for x in ["HGC", "BIO_COH", "FUNC_ANIMAL", "CONSISTENCY", "ICES"]}
        hgc = sec[k]["HGC"]
        backed = any(c in l4_match or c in l3_match for c in hgc)
        backed_s = any(c in l4_match or c in l3_match_strict for c in hgc)
        checked = any(c in l3_checked or c in l4_checked for c in hgc)
        status = "backed" if backed else ("checked_not_backed" if checked else "not_checkable")
        fa = sec[k]["FUNC_ANIMAL"]
        fa_failed = bool(fa) and all(bool(claim_all_fail.get(c, True)) for c in fa) and \
            not any(c in l4_match or c in l3_match for c in fa)

        def adjudicate(cap_hgc):
            a, why = dict(s), []
            if cap_hgc:
                if a["HGC"] > 3.0:
                    a["HGC"], _ = 3.0, why.append("C1")
                if a["ICES"] > 3.9:
                    a["ICES"], _ = 3.9, why.append("C2")
            if fa_failed and a["FUNC_ANIMAL"] > 2.0:
                a["FUNC_ANIMAL"], _ = 2.0, why.append("C3")
            return a, ",".join(why)

        A, whyA = adjudicate(status == "checked_not_backed")
        B, whyB = adjudicate(status != "backed")
        S, whyS = adjudicate(checked and not backed_s)
        rows.append({"pair": o.pair, "run": o.run, "hgc_status": status, "hgc_backed_strict": int(backed_s),
                     "func_all_failed": int(fa_failed),
                     **{f"orig_{x}": v for x, v in s.items()}, "orig_verdict": band(s["ICES"]),
                     "A_ICES": A["ICES"], "A_HGC": A["HGC"], "A_FUNC": A["FUNC_ANIMAL"], "A_verdict": band(A["ICES"]),
                     "A_reasons": whyA, "B_ICES": B["ICES"], "B_verdict": band(B["ICES"]), "B_reasons": whyB,
                     "S_ICES": S["ICES"], "S_verdict": band(S["ICES"]), "S_reasons": whyS})
    df = pd.DataFrame(rows)
    df.to_csv(RESULTS / "L5_draft.tsv", sep="\t", index=False)

    sup = lambda v: v.isin(["Strong", "Very Strong"])
    print("supported outputs (ICES >= 4) by run:", file=sys.stderr)
    for run in ["stream", "batch"]:
        d = df[df.run == run]
        print(f"  {run:6s} original {sup(d.orig_verdict).sum():5d} | A {sup(d.A_verdict).sum():5d} | "
              f"B {sup(d.B_verdict).sum():5d} | S {sup(d.S_verdict).sum():5d}", file=sys.stderr)
    if df.run.nunique() < 2:  # post-cutoff cohort: stream run only
        return
    p = df.pivot(index="pair", columns="run")
    for v in ["orig", "A", "B", "S"]:
        a, b = sup(p[(f"{v}_verdict", "stream")]), sup(p[(f"{v}_verdict", "batch")])
        print(f"  {v:4s}: stream/batch binary agreement {(a == b).mean():.4f}; flips {(a != b).sum()}; "
              f"ever supported {(a | b).sum()}", file=sys.stderr)


if __name__ == "__main__":
    main()
