"""Step 15: run-to-run stability (gap #3, reviewer 2 Q5). Free, offline.

Questions
  1. How far apart are the two runs' ICES scores, overall and on flip pairs (one run supported, ICES >= 4, the other
     not)? Are flips threshold noise or real disagreement?
  2. Which subscore moves on flips?
  3. Do the big flips (|dICES| > 1) come from the two runs assessing different conditions (L1)?
  4. Verification tier of the supported side of a flip vs pairs supported in both runs.
  5. Why do batch supported verdicts reach tier A less often than stream ones?
Writes results/flips/: pairs.tsv (one row per pair, used by 16_clean_flip_rs.R), big_flips.tsv, FLIPS.md
"""
import sys

import numpy as np
import pandas as pd

from common import RESULTS

R = lambda p: pd.read_csv(p, sep="\t", dtype=str, keep_default_na=False)
OUT = RESULTS / "flips"
SUBS = ["HGC", "BIO_COH", "FUNC_ANIMAL", "CONSISTENCY", "ICES"]
SUP = {"Strong", "Very Strong"}


def main():
    OUT.mkdir(exist_ok=True)
    o = R(RESULTS / "outputs.tsv")
    for c in SUBS:
        o[c] = o[c].astype(float)
    c = R(RESULTS / "clean" / "outputs_clean.tsv")[["pair", "run", "tier", "A_strict", "A_strict_nollm", "adj_verdict"]]
    c["A_strict"], c["A_strict_nollm"] = c.A_strict.eq("True"), c.A_strict_nollm.eq("True")
    l1 = R(RESULTS / "L1_full" / "L1.tsv")[["pair", "run", "assessed_condition", "mapped_to", "relation"]]
    o = o.merge(c, on=["pair", "run"]).merge(l1, on=["pair", "run"], how="left")
    w = o.pivot(index="pair", columns="run")
    p = pd.DataFrame(index=w.index)
    for s in SUBS:
        p[f"{s}_stream"], p[f"{s}_batch"] = w[(s, "stream")].astype(float), w[(s, "batch")].astype(float)
        p[f"d_{s}"] = p[f"{s}_stream"] - p[f"{s}_batch"]
    for x in ["verdict", "tier", "A_strict", "A_strict_nollm", "assessed_condition", "mapped_to", "relation"]:
        p[f"{x}_stream"], p[f"{x}_batch"] = w[(x, "stream")], w[(x, "batch")]
    p["sup_stream"], p["sup_batch"] = p.ICES_stream >= 4, p.ICES_batch >= 4
    p["ICES_mean"] = (p.ICES_stream + p.ICES_batch) / 2
    p["abs_d"] = p.d_ICES.abs().round(2)
    p["cls"] = np.select([p.sup_stream & p.sup_batch, p.sup_stream ^ p.sup_batch], ["both", "flip"], "neither")
    p["flip_kind"] = ""
    f = p.cls == "flip"
    p.loc[f, "flip_kind"] = np.where(p.loc[f, "abs_d"] <= 1.0, "near_threshold", "large")
    p["sup_mean"] = p.ICES_mean >= 4
    p.reset_index().to_csv(OUT / "pairs.tsv", sep="\t", index=False)

    L = ["# Run-to-run stability (gap #3, R2 Q5)", "", "Script `code/15_flips.py` (free, offline). Pairs: "
         f"{len(p):,}; streaming vs batch GPT-5 outputs from the same prompt.", ""]

    # 1. agreement
    same5 = (p.verdict_stream == p.verdict_batch).mean()
    binary = (p.sup_stream == p.sup_batch).mean()
    nsup = int(p.sup_stream.sum() + p.sup_batch.sum())
    nflip = int(f.sum())
    L += ["## 1. How far apart are the two runs?", "",
          f"- same five-level verdict: {same5:.1%} (the {same5:.1%} the reviewer read in Fig. S5C)",
          f"- same binary call (ICES >= 4 or not): {binary:.2%}; flip pairs {nflip} = {nflip / nsup:.1%} of the "
          f"{nsup:,} supported calls (the reviewer's ~1 in 9) and {nflip / ((p.sup_stream | p.sup_batch).sum()):.1%} "
          f"of the {(p.sup_stream | p.sup_batch).sum():,} pairs supported in at least one run",
          f"- |dICES| <= 0.5: {(p.abs_d <= 0.5).mean():.1%} of pairs; <= 1.0: {(p.abs_d <= 1.0).mean():.1%}; "
          f"> 1.0: {(p.abs_d > 1.0).sum():,} pairs ({(p.abs_d > 1.0).mean():.1%})",
          f"- Pearson r between runs: {np.corrcoef(p.ICES_stream, p.ICES_batch)[0, 1]:.3f}; "
          f"Spearman {p.ICES_stream.rank().corr(p.ICES_batch.rank()):.3f}", ""]
    bins = [0, 0.25, 0.5, 0.75, 1.0, 1.5, 2.0, 10]
    lab = ["<=0.25", "0.25-0.5", "0.5-0.75", "0.75-1.0", "1.0-1.5", "1.5-2.0", ">2.0"]
    tab = pd.crosstab(pd.cut(p.abs_d, bins, labels=lab, include_lowest=True), p.cls)
    L += ["|dICES| between runs, by class:", "", "| abs(dICES) | both supported | flip | neither | all |",
          "|---|--:|--:|--:|--:|"]
    for b in lab:
        r = tab.loc[b] if b in tab.index else pd.Series(dtype=int)
        L.append(f"| {b} | {r.get('both', 0):,} | {r.get('flip', 0):,} | {r.get('neither', 0):,} | {int(r.sum()):,} |")
    ff = p[f]
    lo, hi = ff[["ICES_stream", "ICES_batch"]].min(axis=1), ff[["ICES_stream", "ICES_batch"]].max(axis=1)
    L += ["", f"Flip pairs: {(ff.flip_kind == 'near_threshold').sum()} of {nflip} "
          f"({(ff.flip_kind == 'near_threshold').mean():.1%}) differ by <= 1.0 point. Median lower score "
          f"{lo.median():.1f}, median higher score {hi.median():.1f}; "
          f"{((lo >= 3.5) & (hi < 4.5)).sum()} ({((lo >= 3.5) & (hi < 4.5)).mean():.1%}) have both scores in [3.5, 4.5). "
          f"Mean of the two runs >= 4 for {int(ff.sup_mean.sum())} of {nflip}.", ""]
    L += ["Direction: stream supported / batch not = "
          f"{int((ff.sup_stream).sum())}; batch supported / stream not = {int((ff.sup_batch).sum())}.", ""]

    # 2. subscores
    L += ["## 2. Which subscore moves?", "", "Mean |d| between runs (0-6 scale):", "",
          "| subscore | flip pairs | both supported | neither | all pairs |", "|---|--:|--:|--:|--:|"]
    for s in SUBS:
        g = p.groupby("cls")[f"d_{s}"].apply(lambda x: x.abs().mean())
        L.append(f"| {s} | {g.get('flip', 0):.2f} | {g.get('both', 0):.2f} | {g.get('neither', 0):.2f} | "
                 f"{p[f'd_{s}'].abs().mean():.2f} |")
    # which subscore is higher on the supported side
    ss = np.where(ff.sup_stream, 1, -1)
    L += ["", "On flip pairs, supported side minus unsupported side (mean):", ""]
    L += ["| " + " | ".join(SUBS) + " |", "|" + "--:|" * len(SUBS),
          "| " + " | ".join(f"{(ff[f'd_{s}'] * ss).mean():+.2f}" for s in SUBS) + " |", ""]

    # 3. big flips and L1
    big = ff[ff.flip_kind == "large"].copy()
    same_cond = lambda d: (d.mapped_to_stream == d.mapped_to_batch) & d.mapped_to_stream.ne("")
    L += ["## 3. Large flips (|dICES| > 1.0)", "",
          f"{len(big)} pairs. Same condition assessed in both runs (L1 MeSH mapping identical): "
          f"{int(same_cond(big).sum())}; L1 relation differs between runs: "
          f"{int((big.relation_stream != big.relation_batch).sum())}. "
          f"For comparison, all flips: same mapping {same_cond(ff).mean():.1%}; all pairs "
          f"{same_cond(p).mean():.1%}.", "",
          "Listed in `big_flips.tsv` with both runs' scores, conditions and tiers.", ""]
    big.reset_index()[["pair", "ICES_stream", "ICES_batch", "d_HGC", "d_BIO_COH", "d_FUNC_ANIMAL", "d_CONSISTENCY",
                       "assessed_condition_stream", "assessed_condition_batch", "relation_stream", "relation_batch",
                       "tier_stream", "tier_batch", "A_strict_stream", "A_strict_batch"]].to_csv(
        OUT / "big_flips.tsv", sep="\t", index=False)

    # 4. verification on the supported side
    def side(d, run, col):
        x = d[d[f"sup_{run}"]]
        return x[f"{col}_{run}"].astype(bool)
    L += ["## 4. Is the supported side of a flip less verified?", "",
          "A_strict = >=1 HGC claim backed by a record about the target gene AND the asked indication (14_clean.py). "
          "'no LLM' uses only the routes run on both runs, so stream and batch are comparable.", "",
          "| run | measure | supported in both runs | supported only in this run (flip) |", "|---|---|--:|--:|"]
    for run in ["stream", "batch"]:
        for col, nm in [("A_strict", "A_strict"), ("A_strict_nollm", "A_strict, no LLM")]:
            a, b = side(p[p.cls == "both"], run, col), side(ff, run, col)
            L.append(f"| {run} | {nm} | {a.sum()}/{len(a)} ({a.mean():.1%}) | {b.sum()}/{len(b)} ({b.mean():.1%}) |")
    vs, vb = p.sup_stream & p.A_strict_nollm_stream, p.sup_batch & p.A_strict_nollm_batch
    L += ["", f"If 'supported' required verification (ICES >= 4 AND A_strict, no LLM) in each run: stream {int(vs.sum())}, "
          f"batch {int(vb.sum())}, flips {int((vs ^ vb).sum())} of {int((vs | vb).sum())} ever-supported "
          f"({(vs ^ vb).sum() / (vs | vb).sum():.1%}; was {nflip / (p.sup_stream | p.sup_batch).sum():.1%}).", ""]

    # 5. tier asymmetry
    L += ["## 5. Stream vs batch tier asymmetry", "",
          "Tier A (11_l5.py) adds an L3-LLM route that was run on the streaming outputs only (13,022 calls). Without "
          "that route the two runs are verified at the same rate:", "",
          "| run | supported | tier A (with LLM route where run) | hgc_status backed (no LLM) | A_strict | "
          "A_strict without LLM |", "|---|--:|--:|--:|--:|--:|"]
    oc = R(RESULTS / "clean" / "outputs_clean.tsv")
    cl = R(RESULTS / "clean" / "claims_clean.tsv")
    l3 = R(RESULTS / "L3_refs.tsv")
    l3_ok = set(l3[l3.L3_label == "db_supports_indication"].claim_id)
    h = cl[(cl.section == "HGC") & (cl.claim_id.isin(l3_ok) | cl.paper_gene_indication.eq("True"))]
    nollm = set(zip(h.pair, h.run))
    for run in ["stream", "batch"]:
        d = oc[(oc.run == run) & oc.adj_verdict.isin(SUP)]
        n = len(d)
        q = lambda m: f"{int(m.sum())} ({m.mean():.1%})"
        L.append(f"| {run} | {n} | {q(d.tier.eq('A_verified'))} | {q(d.hgc_status.eq('backed'))} | "
                 f"{q(d.A_strict.eq('True'))} | {q(pd.Series([(a, b) in nollm for a, b in zip(d.pair, d.run)]))} |")
    L.append("")
    (OUT / "FLIPS.md").write_text("\n".join(L))
    print("\n".join(L), file=sys.stderr)


if __name__ == "__main__":
    main()
