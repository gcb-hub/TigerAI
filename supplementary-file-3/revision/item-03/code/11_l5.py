"""Step 11 — L5 v1 (agreed 2026-11-19): verification tier for every output; scores change ONLY for confirmed errors.

Tier (reported, never changes a score) — human-genetics (HGC) evidence:
  A_verified          >=1 HGC claim backed: the cited record's disease matches the indication (L4, sim >= 0.8), or the
                      cited database holds a record for the target gene at the indication or a narrower MeSH term (L3
                      structured, Open Targets), or the L3-LLM check finds an HGC claim supported / partially supported
                      by its retrieved sources
  B_checked_unmatched HGC citations could be checked, none matches the indication
  C_unverifiable      no HGC citation could be checked

Confirmed errors (the only score changes; ICES capped at 3.9 -> verdict at most Moderate):
  E1 wrong condition   L1 stage 1 (MeSH tree) flags 'different'/'different_close'; stage 2 (12_l1_judge.py, LLM with MeSH
                       definitions) labels 'different_condition'; results/L1_judge/human_review.tsv overrides
                       (decision E1 / not_E1) for every case that would change a verdict
Flag only (NOT a score change; v1 E2 dropped 2026-11-19 after the full L3 run): 96% of L3-LLM 'contradicted' HGC claims
rested on a database having no matching record (absence of a record, often an Open Targets coverage gap or a narrower-
term mapping gap), and the paper/OMIM-based remainder were mostly detail slips (wrong OMIM subtype number).
  F_source_contradiction  >=1 HGC claim contradicted by a retrieved paper / OMIM record (not by database absence)
Inputs used when present: results/L1_full/L1.tsv (else results/pilot_L1/L1.tsv), results/L3_full/claims.tsv
(else results/L3_pilot100/claims.tsv). Output: results/L5_v1.tsv
"""
import sys

import pandas as pd

from common import RESULTS

R = lambda p: pd.read_csv(p, sep="\t", dtype=str, keep_default_na=False)
BANDS = [(5.0, "Very Strong"), (4.0, "Strong"), (3.0, "Moderate"), (2.0, "Weak"), (0.0, "Insufficient")]
band = lambda x: next(n for lo, n in BANDS if x >= lo)


def first(*paths):
    return next((p for p in paths if p.exists()), None)


def main():
    l5d = R(RESULTS / "L5_draft.tsv")          # hgc_status computed from L2/L3-structured/L4
    df = l5d[["pair", "run", "hgc_status"] + [c for c in l5d.columns if c.startswith("orig_")]].copy()
    df["tier"] = df.hgc_status.map({"backed": "A_verified", "checked_not_backed": "B_checked_unmatched",
                                    "not_checkable": "C_unverifiable"})

    # ---- E1 from L1
    l1p = first(RESULTS / "L1_full" / "L1.tsv", RESULTS / "pilot_L1" / "L1.tsv")
    l1 = R(l1p)[["pair", "run", "relation", "first_candidate_relation", "assessed_condition", "mapped_to"]]
    df = df.merge(l1, on=["pair", "run"], how="left")
    df["L1_checked"] = df.relation.ne("") & df.relation.notna()
    jp = RESULTS / "L1_judge" / "judge.tsv"
    if jp.exists():
        j = R(jp)
        e1 = set(zip(j[j.judge_label == "different_condition"].pair, j[j.judge_label == "different_condition"].run))
        hr = RESULTS / "L1_judge" / "human_review.tsv"
        for h in (R(hr).itertuples() if hr.exists() else []):
            (e1.add if h.decision == "E1" else e1.discard)((h.pair, h.run))
        df["E1"] = [(p, r) in e1 for p, r in zip(df.pair, df.run)]
    else:   # stage 1 only (not reliable at scale)
        df["E1"] = df.relation.eq("different")
    df["L1_review_flag"] = df.first_candidate_relation.eq("different") & ~df.E1

    # ---- L3-LLM (streaming only): tier upgrade + source-contradiction flag
    l3p = first(RESULTS / "L3_full" / "claims.tsv", RESULTS / "L3_pilot100" / "claims.tsv")
    df["L3_llm_checked"], df["F_source_contradiction"] = False, False
    if l3p:
        k = R(l3p)
        l2 = R(RESULTS / "L2_refs.tsv")
        kinds = l2.groupby("claim_id").kind.agg(set)
        db_only = k.claim_id.map(kinds).map(lambda x: isinstance(x, set) and x <= {"gene_page", "search", "home",
                                                                                     "trait_page"})
        hg = k[(k.section == "HGC") & (k.polarity == "asserts_evidence_for")]
        m = (df.run == "stream") & df.pair.isin(set(k.pair))
        df.loc[m, "L3_llm_checked"] = True
        sup_pairs = set(hg[hg.support.isin(["supported", "partially_supported"])].pair)
        df.loc[m & df.pair.isin(sup_pairs), "tier"] = "A_verified"
        f = set(hg[(hg.support == "contradicted") & ~db_only.loc[hg.index]].pair)
        df.loc[m & df.pair.isin(f), "F_source_contradiction"] = True

    # ---- adjudicate
    ices = df.orig_ICES.astype(float)
    err = df.E1
    df["adj_ICES"] = ices.where(~err | (ices <= 3.9), 3.9)
    df["adj_verdict"] = df.adj_ICES.map(band)
    df["reasons"] = df.E1.map({True: "E1", False: ""})
    df.to_csv(RESULTS / "L5_v1.tsv", sep="\t", index=False)

    sup = lambda v: v.isin(["Strong", "Very Strong"])
    print(f"inputs: L1={l1p.relative_to(RESULTS)}  L3-LLM={l3p.relative_to(RESULTS) if l3p else 'none'}",
          file=sys.stderr)
    for run in ["stream", "batch"]:
        d = df[df.run == run]
        s0, s1 = sup(d.orig_verdict), sup(d.adj_verdict)
        print(f"{run}: L1 checked {int(d.L1_checked.sum()):,}, L3-LLM checked {int(d.L3_llm_checked.sum()):,} | "
              f"E1 {int(d.E1.sum())}, F {int(d.F_source_contradiction.sum())} | supported {int(s0.sum())} -> {int(s1.sum())} | "
              f"tiers among supported: {d[s0].tier.value_counts().to_dict()}", file=sys.stderr)


if __name__ == "__main__":
    main()
