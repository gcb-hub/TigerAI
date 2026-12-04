"""Item #7, step 4 (free, offline): one mutually exclusive taxonomy of the GPT-5-only pairs (the setdiff).

For every pair that GPT-5 (ICES Strong/Very Strong) supports but human curation (Minikel et al.) does not, assign
exactly one category, by the evidence GPT-5 relied on and whether an independent record of that same evidence type
exists at the asked indication:

  E  non-genetic       HGC < 3: the Strong verdict rests on biology / function / consistency, not human genetics
  A  somatic           GPT-5's main human-genetics evidence is somatic (cancer driver) -- excluded by Minikel's rule
  B  germline, confirmed at the indication   Open Targets germline record (Mendelian / GWAS / burden) at the
                       indication (sim >= 0.8 or MeSH descendant), OR the item #3 agents back an HGC claim with a
                       record about both the gene and the indication (A_strict)
  C  germline, related trait only            not confirmed at the indication, but Minikel or Open Targets has
                       germline evidence for the gene at a related trait (similarity 0.5-0.8)
  D  germline, unconfirmed                   none of the above

Order of precedence: E, A, B, C, D. Somatic pairs (A) also get a confirmation flag (Open Targets somatic record at
the indication, or A_strict), reported as a column, not a separate category.

Agent judgments come from item #3 (claim-checking agent, support_clean; A_strict), stream run, both cohorts.

Cohorts:
  13k         all 13,022 benchmark pairs (item-07 results/pairs_13k.tsv, built by 02_build.py)
  postcutoff  the 1,711-pair strict out-of-time set (item #5, oot_label not NA)

Run from the repo root with the item-06 venv (pandas):
  revision/item-06/.venv/bin/python revision/item-07/code/04_setdiff.py
Writes results/setdiff_pairs_13k.tsv, results/setdiff_pairs_postcutoff.tsv.
"""
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[3]
OUT = ROOT / "revision" / "item-07" / "results"
I3 = ROOT / "revision" / "item-03"
I5 = ROOT / "revision" / "item-05"
CUT = 0.8
GERMLINE_SRC = ["mendelian", "gwas", "burden"]

CATS = {
    "E": "E non-genetic (HGC < 3)",
    "A": "A somatic cancer-driver evidence",
    "B": "B germline, confirmed at the indication",
    "C": "C germline, related trait only",
    "D": "D germline, unconfirmed",
}


def tf(s):
    return s.astype(str).str.lower().isin(["true", "1", "1.0"])


def agent_table(results_dir):
    """Per pair (stream run): A_strict and the claim-checking agent's labels for HGC claims."""
    o = pd.read_csv(results_dir / "clean" / "outputs_clean.tsv", sep="\t")
    o = o[o.run == "stream"][["pair", "A_strict"]].rename(columns={"pair": "uid"})
    o["A_strict"] = tf(o.A_strict)
    c = pd.read_csv(results_dir / "clean" / "claims_clean.tsv", sep="\t", low_memory=False,
                    usecols=["pair", "run", "section", "support_clean"])
    c = c[(c.run == "stream") & (c.section == "HGC")]
    lab = pd.crosstab(c.pair, c.support_clean)
    for k in ["supported", "partially_supported", "not_supported", "contradicted", "cannot_assess"]:
        if k not in lab:
            lab[k] = 0
    a = pd.DataFrame({
        "hgc_claims": c.groupby("pair").size(),
        "agent_hgc_supported": lab.supported > 0,
        "agent_hgc_contradicted_only": (lab.contradicted + lab.not_supported > 0)
        & (lab.supported + lab.partially_supported == 0),
    }).rename_axis("uid").reset_index()
    return o.merge(a, on="uid", how="left")


def ot_flags(path):
    o = pd.read_csv(path, sep="\t")
    f = pd.DataFrame({"uid": o.uid})
    for s in GERMLINE_SRC + ["somatic"]:
        f[f"ot_{s}"] = o[f"ot_{s}_sim"].fillna(0).values >= CUT
    f["ot_germline"] = f[[f"ot_{s}" for s in GERMLINE_SRC]].any(axis=1)
    f["ot_germline_best_sim"] = o[[f"ot_{s}_sim" for s in GERMLINE_SRC]].max(axis=1).values
    return f


def categorize(d):
    """d: GPT-supported, human-unsupported pairs with HGC, primary_class, ot_*, A_strict, similarity."""
    germ_conf = d.ot_germline | d.A_strict
    related = np.fmax(d.similarity.fillna(0), d.ot_germline_best_sim.fillna(0)) >= 0.5
    key = np.select(
        [d.HGC < 3, d.primary_class == "somatic (cancer)", germ_conf, related],
        ["E", "A", "B", "C"], "D")
    d = d.assign(cat_key=key)
    d["category"] = d.cat_key.map(CATS)
    d["somatic_confirmed"] = np.where(d.cat_key == "A", d.ot_somatic | d.A_strict, np.nan)
    return d


def group_of(gpt, hum):
    return np.select([gpt & hum, gpt & ~hum, ~gpt & hum], ["BOTH", "GPT_ONLY", "HUMAN_ONLY"], "NEITHER")


def build_13k():
    d = pd.read_csv(OUT / "pairs_13k.tsv", sep="\t", low_memory=False)
    keep = ["uid", "gene", "indication_mesh_id", "indication_mesh_term", "group", "outcome", "launched",
            "succ_p_1", "succ_1_2", "succ_2_3", "succ_3_a", "phase", "target_status", "genetic_insight",
            "oncology", "primary_class", "HGC", "ICES", "verdict", "similarity", "drug_kw_reasoning"]
    d = d[keep].copy()
    for c in ["launched", "oncology", "drug_kw_reasoning"]:
        d[c] = tf(d[c])
    d = d.merge(ot_flags(OUT / "ot_by_source.tsv"), on="uid", how="left")
    d = d.merge(agent_table(I3 / "results"), on="uid", how="left")
    d["A_strict"] = d.A_strict.fillna(False).astype(bool)
    g = d.group == "GPT_ONLY"
    d.loc[g, ["cat_key", "category", "somatic_confirmed"]] = categorize(d[g])[["cat_key", "category", "somatic_confirmed"]]
    return d


def build_postcutoff():
    p = pd.read_csv(I5 / "results" / "compiled" / "post_cutoff_compiled.tsv", sep="\t", low_memory=False)
    p = p[p.oot_label.notna()].copy()
    p["gpt"] = tf(p.gpt5_supported)
    p["hum"] = tf(p.human_supported)
    p["group"] = group_of(p.gpt.values, p.hum.values)
    p["launched"] = p.oot_label == 1
    p["admin_only"] = tf(p.oot_admin_only)
    d = p[["uid", "gene", "indication_mesh_id", "indication_mesh_term", "group", "launched", "admin_only",
           "HGC", "ICES", "verdict", "similarity"]].copy()
    f = pd.read_csv(I5 / "results" / "ices_only" / "features.tsv", sep="\t")
    f = f[f.cohort == "post-cutoff"][["uid", "primary_class", "oncology", "drug_kw_reasoning"]]
    d = d.merge(f, on="uid", how="left")
    miss = d[(d.group != "NEITHER") & (d.group != "HUMAN_ONLY") & d.primary_class.isna()]
    if len(miss):
        d = fill_features(d, miss.uid)
    for c in ["oncology", "drug_kw_reasoning"]:
        d[c] = tf(d[c].fillna(False))
    d = d.merge(ot_flags(OUT / "ot_by_source_postcutoff.tsv"), on="uid", how="left")
    d = d.merge(agent_table(I3 / "results_postcutoff"), on="uid", how="left")
    d["A_strict"] = d.A_strict.fillna(False).astype(bool)
    g = d.group == "GPT_ONLY"
    assert d.loc[g, "primary_class"].notna().all()
    d.loc[g, ["cat_key", "category", "somatic_confirmed"]] = categorize(d[g])[["cat_key", "category", "somatic_confirmed"]]
    return d


def fill_features(d, uids):
    """Evidence class for GPT-supported OOT pairs outside item #5's 5,628 cohort (no usable phase)."""
    import importlib.util
    spec = importlib.util.spec_from_file_location("ices_only", I5 / "code" / "07_ices_only.py")
    m = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(m)
    p = pd.read_csv(I5 / "results" / "compiled" / "post_cutoff_compiled.tsv", sep="\t", low_memory=False)
    files = p.set_index("uid").gpt5_file
    indic = pd.read_csv(ROOT / "genetic_support-main" / "data" / "indic.tsv", sep="\t").set_index("indication_mesh_id")
    rows = []
    for u in uids:
        F = m.features(files[u])
        cls = {c: F[f"cls_{c}"] for c in ["somatic", "mendelian", "gwas", "qtl_mr", "burden"]}
        mesh = d.loc[d.uid == u, "indication_mesh_id"].iloc[0]
        onc = "oncology" in str(indic.areas.get(mesh, ""))
        pc = ("somatic (cancer)" if cls["somatic"] and onc else "Mendelian / rare germline"
              if cls["mendelian"] and not cls["gwas"] else "common-variant / QTL / MR / burden"
              if cls["gwas"] or cls["qtl_mr"] or cls["burden"] else "none of these")
        rows.append((u, pc, onc, F["drug_kw_reasoning"]))
    f = pd.DataFrame(rows, columns=["uid", "primary_class", "oncology", "drug_kw_reasoning"]).set_index("uid")
    d = d.set_index("uid")
    d.update(f)
    print(f"filled evidence class for {len(rows)} post-cutoff pairs outside the 5,628 cohort")
    return d.reset_index()


def main():
    a = build_13k()
    a.to_csv(OUT / "setdiff_pairs_13k.tsv", sep="\t", index=False)
    b = build_postcutoff()
    b.to_csv(OUT / "setdiff_pairs_postcutoff.tsv", sep="\t", index=False)
    for nm, d in [("13k", a), ("post-cutoff 1,711", b)]:
        print(f"\n{nm}: groups {d.group.value_counts().to_dict()}")
        g = d[d.group == "GPT_ONLY"]
        print(g.category.value_counts().sort_index().to_string())


if __name__ == "__main__":
    main()
