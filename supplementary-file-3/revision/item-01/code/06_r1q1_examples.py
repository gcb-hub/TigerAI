"""R1 comment 1 example set.

Examples must satisfy exactly two conditions:
  1. after GPT-5's knowledge cutoff: the FDA approval is on or after 2024-10-01 AND it is the first approval ever of
     that gene-indication pair (no earlier drug on the same target for the same indication, any country), so the
     model could not have learned that the pair works;
  2. a recent FDA-approved drug: a new drug or a new indication (not a biosimilar/generic), date checked against FDA.

Both item #5 post-cutoff pairs and 13k-cohort pairs qualify; the source is labelled. Every non-CDER date was checked
against FDA / company sources on 2026-11-28 (FDA_CHECK below); CDER novel approvals use FDA's own list.

Outputs: results/r1q1_examples.tsv, results/r1q1_hit_rate.tsv. Free and offline. Run with the pg-1 venv.
"""
import importlib.util
from pathlib import Path

import pandas as pd

ITEM = Path(__file__).resolve().parents[1]
RES = ITEM / "results"
spec = importlib.util.spec_from_file_location("join", ITEM / "code/02_join_scores.py")
join = importlib.util.module_from_spec(spec)
spec.loader.exec_module(join)

# (drug, mesh_term) -> verified FDA date, source; None date = drop (earlier same-target approval, so not first-ever)
FDA_CHECK = {
    ("etuvetidigene autotemcel", "Wiskott-Aldrich Syndrome"): ("2025-12-09", "FDA press release (first WAS gene therapy)"),
    ("marnetegragene autotemcel", "Leukocyte-Adhesion Deficiency Syndrome"): ("2026-03-26", "FDA press release (accelerated)"),
    ("pariglasgene brecaparvovec", "Glycogen Storage Disease Type I"): ("2026-08-19", "company / trade press (accelerated)"),
    ("lunsotogene parvec", "Hearing Loss"): ("2026-04-23", "trade press (accelerated)"),
    ("setmelanotide", "Hypothalamic Diseases"): ("2026-03-19", "FDA approval letter 213793 s009"),
    ("belzutifan", "Adrenal Gland Neoplasms"): ("2025-05-14", "FDA 'FDA approves belzutifan for PPGL'"),
    ("deucravacitinib", "Arthritis, Psoriatic"): ("2026-03-06", "company press release"),
    ("pegcetacoplan", "Glomerulonephritis"): ("2025-07-28", "FDA approval letter 215014 s011"),
    ("benralizumab", "Hypereosinophilic Syndrome"): ("2026-05-13", "FDA approval letter 761070 s023"),
    ("emapalumab", "Macrophage Activation Syndrome"): ("2025-06-27", "FDA approval letter 761107 s018"),
    ("iptacopan", "Glomerulonephritis"): ("2025-03-20", "FDA news release, C3G (Citeline said 2025-02-13)"),
    ("capivasertib", "Prostatic Neoplasms"): ("2026-06-12", "FDA 'FDA approves capivasertib ... PTEN-deficient'"),
    ("garadacimab", "Angioedemas, Hereditary"): ("2025-06-16", "Drugs@FDA (Citeline date missing)"),
    ("ravulizumab", "Glomerulonephritis, IGA"): ("2026-10-21", "company release (accelerated)"),
    # not first-ever: an earlier drug on the same target was already approved for the same indication
    ("sotorasib", "Colorectal Neoplasms"): (None, "adagrasib + cetuximab, KRAS G12C CRC, 2024-06-21"),
    ("tildrakizumab", "Arthritis, Psoriatic"): (None, "guselkumab 2020 / risankizumab 2022 (IL-23) in PsA"),
    ("iptacopan", "Glomerulonephritis, IGA"): (None, "iptacopan IgAN accelerated 2024-08-07 (pre-cutoff); 2026 = full approval"),
}
NOT_FIRST = {k for k, v in FDA_CHECK.items() if v[0] is None}


def main() -> None:
    sp = pd.read_csv(RES / "approval_pairs_scored.tsv", sep="\t")
    scores = join.load_scores()
    fda = pd.read_csv(ITEM / "data/fda_novel_approvals_post_cutoff.tsv", sep="\t")
    stems = {r.ingredient.split(",")[0].split()[0].lower(): (r.approval_date, r.brand) for r in fda.itertuples()}

    def cder(drug):
        d = drug.lower()
        return next((v for s, v in stems.items() if d.startswith(s)), None)

    sp["key"] = list(zip(sp.drug.str.replace(r" (citrate|hydrochloride)$", "", regex=True), sp.mesh_term))
    sp["not_first"] = sp.key.isin(NOT_FIRST)
    first = (sp.pair_novelty.eq("first approval of pair") & ~sp.follow_on & ~sp.vague_disease
             & sp.scored.astype(bool) & ~sp.not_first)
    # a pair that is not first-ever via one drug is not first-ever at all
    first &= ~sp.uid.isin(sp.loc[sp.not_first, "uid"])
    fe = sp[first].copy()

    up = sp[sp.scored.astype(bool)].drop_duplicates("uid")
    bg = scores[~scores.uid.isin(up.uid)]
    rows = [join.rate_row("first-ever pair approval, FDA-verified (R1Q1 set)", fe.drop_duplicates("uid"), bg)]
    for src in ("new", "historical"):
        rows.append(join.rate_row(f"  ... {src} pairs", fe[fe.source == src].drop_duplicates("uid"),
                                  bg[bg.source == src]))
    hr = pd.DataFrame(rows)
    hr.to_csv(RES / "r1q1_hit_rate.tsv", sep="\t", index=False)

    ex = fe[fe.gpt5_supported.astype(bool)].copy()
    ex["fda_date"], ex["fda_source"] = None, None
    for i, r in ex.iterrows():
        c = cder(r.drug)
        if c and str(c[0]) >= "2024-10-01":
            ex.loc[i, ["fda_date", "fda_source"]] = [c[0], f"FDA CDER Novel Drug Approvals ({c[1]})"]
        elif r.key in FDA_CHECK:
            ex.loc[i, ["fda_date", "fda_source"]] = FDA_CHECK[r.key]
    assert ex.fda_date.notna().all(), ex.loc[ex.fda_date.isna(), "drug"].tolist()
    ex = (ex.sort_values("fda_date").groupby("uid", as_index=False)
          .agg(gene=("gene", "first"), mesh_term=("mesh_term", "first"), disease=("disease", "first"),
               drugs=("drug", lambda s: "; ".join(dict.fromkeys(s))),
               first_fda_date=("fda_date", "first"), fda_source=("fda_source", "first"),
               source=("source", "first"), verdict=("verdict", "first"), ICES=("ICES", "first"),
               HGC=("HGC", "first"), human_supported=("human_supported", "first"),
               pre_cutoff_stage=("hist_phase", "first"))
          .sort_values("first_fda_date"))
    ex.to_csv(RES / "r1q1_examples.tsv", sep="\t", index=False)

    print(hr[["set", "approval_pairs", "tigerai_n", "tigerai_pct", "tigerai_bg_pct", "tigerai_OR", "tigerai_p",
              "human_n", "human_pct", "human_bg_pct", "human_OR", "human_p"]].to_string(index=False))
    print(f"\nexamples: {len(ex)} pairs ({(ex.source == 'new').sum()} new, {(ex.source == 'historical').sum()} 13k)")
    print(ex[["gene", "mesh_term", "drugs", "first_fda_date", "source", "verdict", "HGC", "human_supported",
              "pre_cutoff_stage"]].to_string(index=False))


if __name__ == "__main__":
    main()
