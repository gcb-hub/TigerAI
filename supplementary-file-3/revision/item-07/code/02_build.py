"""Item #7, step 2 (free, offline): one row per 13k T-I pair with everything the item #7 analyses need.

Reviewer 2, comment 4: "explain the additional T-I pairs identified by GPT-5 ... improved evidence extraction or
an increased number of false positives?"

Inputs (all already on disk):
  data/pp_13k.tsv                                   Minikel et al. cohort: outcome, human support, best similarity
                                                    of ANY association of the gene to the indication, its source/year
  result-compiled/openai-pooled.tsv                 manuscript GPT-5 ICES output (streaming run; 1,121 supported)
  revision/item-05/results/ices_only/features.tsv   evidence class of every ICES-supported pair (item #5, 07_ices_only.py)
  revision/item-03/results/clean/outputs_clean.tsv  verification tier of every output (item #3, 14_clean.py)
  revision/item-03/results/clean/refs_clean.tsv     cleaned citations (keep/repair/flag/remove)
  revision/item-03/cache/http_cache.sqlite          PubMed / OpenAlex / Crossref metadata (publication years)
  revision/item-07/results/ot_by_source.tsv         Open Targets check by source group (01_ot_by_source.py)
  genetic_support-main/data/indic.tsv               therapy areas

Groups: BOTH, GPT_ONLY (ICES Strong/Very Strong, human unsupported), HUMAN_ONLY, NEITHER.

Writes revision/item-07/results/pairs_13k.tsv
"""
import json
import sqlite3
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[3]
OUT = ROOT / "revision" / "item-07" / "results"
SUP = {"Strong", "Very Strong"}
CUT = 0.8
FREEZE_YEAR = 2023   # Minikel et al. association data: OTG 22.09 + 2023 additions; cited papers from 2023 on are newer

# HGC citation source (item-03 refs_clean 'source') -> was this resource used by Minikel et al.?
MINIKEL_SOURCES = {"gwas", "opentargets", "otg", "genebass", "omim", "intogen", "intogen.org"}


def years():
    db = sqlite3.connect(ROOT / "revision" / "item-03" / "cache" / "http_cache.sqlite")
    y = {}
    for src, key, body in db.execute("SELECT source, key, body FROM cache WHERE source IN ('pubmed','doi') AND body != ''"):
        try:
            v = json.loads(body).get("year")
        except json.JSONDecodeError:
            continue
        if v:
            y[(("pmid" if src == "pubmed" else "doi"), key.lower())] = int(v)
    return y


def main():
    pp = pd.read_csv(ROOT / "data" / "pp_13k.tsv", sep="\t", low_memory=False)
    g = pd.read_csv(ROOT / "result-compiled" / "openai-pooled.tsv", sep="\t").rename(columns={"file_name": "uid"})
    d = pp.merge(g[["uid", "verdict", "HGC", "BIO_COH", "FUNC_ANIMAL", "CONSISTENCY", "ICES"]], on="uid", how="left",
                 validate="1:1")
    assert d.verdict.notna().all() and len(d) == 13022
    d["HUMAN"] = d.target_status.eq("genetically supported target")
    d["GPT"] = d.verdict.isin(SUP)
    d["group"] = np.select([d.HUMAN & d.GPT, d.GPT, d.HUMAN], ["BOTH", "GPT_ONLY", "HUMAN_ONLY"], "NEITHER")
    d["launched"] = d.ccat.eq("Launched")
    d["outcome"] = np.where(d.launched, "launched", np.where(d.hcat.notna(), "ended", "active"))
    indic = pd.read_csv(ROOT / "genetic_support-main" / "data" / "indic.tsv", sep="\t").set_index("indication_mesh_id")
    d["oncology"] = d.indication_mesh_id.map(indic.areas).fillna("").str.contains("oncology")

    # Minikel proximity: best similarity of any of the gene's associations (any trait) to the indication
    d["minikel_sim_band"] = np.select(
        [d.similarity.isna(), d.similarity >= CUT, d.similarity >= 0.7, d.similarity >= 0.5],
        ["no association", ">=0.8 (supported)", "0.7-0.8", "0.5-0.7"], "<0.5")

    # evidence class for ICES-supported pairs (item #5)
    f = pd.read_csv(ROOT / "revision" / "item-05" / "results" / "ices_only" / "features.tsv", sep="\t")
    f = f[f.cohort == "13k"][["uid", "primary_class", "cls_somatic", "cls_mendelian", "cls_gwas", "cls_qtl_mr",
                               "cls_burden", "broad_indication", "mesh_depth", "biology_driven"]]
    d = d.merge(f, on="uid", how="left", validate="1:1")
    assert d.primary_class.notna().sum() == d.GPT.sum()

    # verification tier (item #3), streaming run = the manuscript run
    v = pd.read_csv(ROOT / "revision" / "item-03" / "results" / "clean" / "outputs_clean.tsv", sep="\t")
    v = v[v.run == "stream"].rename(columns={"pair": "uid"})[
        ["uid", "adj_verdict", "tier", "tier_strict", "A_strict", "A_strict_nollm", "E1", "refs", "refs_removed"]]
    d = d.merge(v, on="uid", how="left", validate="1:1")
    assert d.tier.notna().all()

    # independent database check (Open Targets, by source group)
    o = pd.read_csv(OUT / "ot_by_source.tsv", sep="\t")
    d = d.merge(o, on="uid", how="left", validate="1:1")
    for s in ["mendelian", "gwas", "burden", "somatic", "animal"]:
        d[f"ot_{s}"] = d[f"ot_{s}_sim"].fillna(0) >= CUT
    d["ot_germline"] = d.ot_mendelian | d.ot_gwas | d.ot_burden
    d["ot_human_any"] = d.ot_germline | d.ot_somatic
    # resources Minikel et al. used (OTG GWAS, Genebass burden, IntOGen; OMIM and PICCOLO have no Open Targets
    # equivalent) vs resources they did not use
    used = ["gwas", "burden", "intogen"]
    not_used = ["cancer_gene_census", "eva", "eva_somatic", "clingen", "gene2phenotype", "genomics_england",
                "orphanet", "uniprot_literature", "uniprot_variants"]
    d["ot_minikel_type"] = np.column_stack([d[f"ot_{s}_sim"].fillna(0) >= CUT for s in used]).any(axis=1)
    d["ot_not_minikel"] = np.column_stack([d[f"ot_{s}_sim"].fillna(0) >= CUT for s in not_used]).any(axis=1)
    for s in not_used + ["intogen"]:
        d[f"ot_{s}"] = d[f"ot_{s}_sim"].fillna(0) >= CUT
    # one mutually exclusive reason per pair (meaningful for GPT-only; computed for all)
    d["miss_reason"] = np.select(
        [d.ot_minikel_type, d.ot_not_minikel, d.similarity.fillna(0) >= 0.5],
        ["1 record in a Minikel-type resource (newer release / other trait mapping)",
         "2 record only in a resource Minikel did not use",
         "3 no indication-level record; Minikel has a related trait (sim 0.5-0.8)"],
        "4 no indication-level record; distant traits only (model inference)")

    # leakage flag: drug / trial keywords in the reasoning summary (item #5 features; ICES-supported pairs only)
    fk = pd.read_csv(ROOT / "revision" / "item-05" / "results" / "ices_only" / "features.tsv", sep="\t")
    fk = fk[fk.cohort == "13k"].set_index("uid")
    d["drug_kw_reasoning"] = d.uid.map(fk.drug_kw_reasoning)

    # HGC citations of the streaming output: which resources, and how recent
    r = pd.read_csv(ROOT / "revision" / "item-03" / "results" / "clean" / "refs_clean.tsv", sep="\t", low_memory=False)
    r = r[(r.run == "stream") & (r.section == "HGC") & r.action.isin(["keep", "repair"])].copy()
    yr = years()
    r["year"] = [yr.get((k, str(i).lower())) if k in ("pmid", "doi") else None for k, i in zip(r.kind, r.clean_ident)]
    src = r.groupby("pair").source.agg(lambda s: "|".join(sorted(set(s))))
    paper = r[r.kind.isin(["pmid", "doi"])]
    agg = pd.DataFrame({
        "hgc_sources": src,
        "hgc_n_refs": r.groupby("pair").size(),
        "hgc_non_minikel_resource": r.groupby("pair").source.agg(
            lambda s: any(x not in MINIKEL_SOURCES and x not in ("doi", "pubmed", "other") for x in s)),
        "hgc_n_papers_dated": paper.groupby("pair").year.count(),
        "hgc_newest_paper": paper.groupby("pair").year.max(),
        "hgc_any_paper_post_freeze": paper.groupby("pair").year.agg(lambda s: bool((s >= FREEZE_YEAR).any())),
    })
    d = d.merge(agg, left_on="uid", right_index=True, how="left")
    d.to_csv(OUT / "pairs_13k.tsv", sep="\t", index=False)
    print(d.group.value_counts().to_string())
    print(pd.crosstab(d.group, d.outcome).to_string())


if __name__ == "__main__":
    main()
