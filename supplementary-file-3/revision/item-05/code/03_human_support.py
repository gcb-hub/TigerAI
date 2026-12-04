"""
Item #5 -- Minikel et al. (2024) "human curation" genetic support for the post-cutoff pairs.

Re-implements the parts of genetic_support-main/pipeline.R::pipeline_best() that decide genetic
support for a T-I pair, using Minikel's own association and similarity data
(genetic_support-main/data/assoc.tsv.gz, sim.tsv.gz, indic.tsv). Their associations end in
2022 (intOGen 2023) -- before GPT-5's cutoff -- so this comparator cannot leak post-cutoff outcomes.

pipeline_best() defaults reproduced:
  * associations = c('OMIM','GWAS')  -> sources OTG, PICCOLO, Genebass, OMIM (intOGen / Somatic excluded)
  * OTG rows need 0.5 <= l2g_share <= 1 (L2G mode) and 2005 <= year <= 2022
  * similarity of a pair = max comb_norm(indication MeSH, association MeSH) over the gene's associations
    (identical MeSH IDs = 1); supported iff similarity >= 0.8
  * require_insight: indication must be in indic.tsv with genetic_insight != 'none'

Validation (--validate): recompute similarity / target_status for the 13,022 pp_13k pairs and
compare with the values stored in pp_13k.tsv.

Output: data/post_cutoff_human_support.tsv  (uid, similarity, human_supported, genetic_insight, in_indic)
"""
import argparse
from pathlib import Path

import numpy as np
import pandas as pd

ITEM = Path(__file__).resolve().parents[1]
ROOT = ITEM.parents[1]
GS = ROOT / "genetic_support-main" / "data"
THRESHOLD = 0.8


def load_assoc():
    a = pd.read_csv(GS / "assoc.tsv.gz", sep="\t", low_memory=False)
    a = a[a.source.isin(["OTG", "PICCOLO", "Genebass", "OMIM"])]
    otg = a.source == "OTG"
    keep = ~otg | (a.l2g_share.notna() & (a.l2g_share >= 0.5) & (a.l2g_share <= 1)
                   & (a.year >= 2005) & (a.year <= 2022))
    return a.loc[keep, ["gene", "mesh_id", "source"]].drop_duplicates()


def load_sim():
    s = pd.read_csv(GS / "sim.tsv.gz", sep="\t")
    return s.set_index(["meshcode_a", "meshcode_b"]).comb_norm


def max_similarity(pairs, assoc, sim):
    """pairs: DataFrame with uid, gene, indication_mesh_id -> Series uid -> max similarity (NaN if no assoc)."""
    j = pairs[["uid", "gene", "indication_mesh_id"]].merge(assoc, on="gene", how="inner")
    idx = pd.MultiIndex.from_arrays([j.indication_mesh_id, j.mesh_id])
    v = sim.reindex(idx).to_numpy()
    v = np.where(j.indication_mesh_id.to_numpy() == j.mesh_id.to_numpy(), 1.0, v)
    j["comb_norm"] = v
    return j.groupby("uid").comb_norm.max().reindex(pairs.uid)


def annotate(pairs, assoc, sim, indic):
    out = pd.DataFrame({"uid": pairs.uid.values})
    out["similarity"] = max_similarity(pairs, assoc, sim).values
    gi = indic.set_index("indication_mesh_id").genetic_insight
    out["in_indic"] = pairs.indication_mesh_id.isin(gi.index).values
    out["genetic_insight"] = pairs.indication_mesh_id.map(gi).fillna("none").values
    out["human_supported"] = (out.similarity >= THRESHOLD).fillna(False)
    out["target_status"] = np.where(out.genetic_insight == "none", "indication lacks genetic insight",
                                    np.where(out.human_supported, "genetically supported target", "unsupported target"))
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--validate", action="store_true")
    a = ap.parse_args()
    assoc, sim = load_assoc(), load_sim()
    indic = pd.read_csv(GS / "indic.tsv", sep="\t")

    if a.validate:
        pp = pd.read_csv(ROOT / "data" / "pp_13k.tsv", sep="\t", low_memory=False)
        pp["uid"] = pp.ti_uid
        r = annotate(pp, assoc, sim, indic).merge(pp[["uid", "similarity", "target_status"]], on="uid",
                                                   suffixes=("", "_pp"))
        both_na = r.similarity.isna() & r.similarity_pp.isna()
        close = (r.similarity - r.similarity_pp).abs() < 1e-6
        print(f"pp_13k validation: {len(r)} pairs | similarity identical {(both_na | close).sum()} "
              f"| target_status identical {(r.target_status == r.target_status_pp).sum()}")
        print(pd.crosstab(r.target_status_pp, r.target_status).to_string())
        bad = r[~(both_na | close)]
        if len(bad):
            print(bad.head(15).to_string())
        return

    pairs = pd.read_csv(ITEM / "data" / "post_cutoff_pairs.tsv", sep="\t", keep_default_na=False)
    out = annotate(pairs, assoc, sim, indic)
    out.to_csv(ITEM / "data" / "post_cutoff_human_support.tsv", sep="\t", index=False)
    print(f"{len(out)} pairs | in indic {out.in_indic.sum()} | genetic insight {(out.genetic_insight != 'none').sum()} "
          f"| human-supported {out.human_supported.sum()} "
          f"(among insight: {out.human_supported[out.genetic_insight != 'none'].sum()})")


if __name__ == "__main__":
    main()
