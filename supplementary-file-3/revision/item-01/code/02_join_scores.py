"""
Item #1 step 2: attach TigerAI (GPT-5 + ICES, manuscript prompt) and human (Minikel-style) genetic
support to every post-cutoff FDA approval, and compute hit rates against background.

Run with the pg-1 venv:
    ../pg-1/.venv/bin/python revision/item-01/code/02_join_scores.py

Scores come from two existing runs (no new queries):
  * 'new'        : item #5 post-cutoff pairs (revision/item-05/results/compiled/post_cutoff_compiled.tsv)
  * 'historical' : the 13,022-pair manuscript cohort (result-compiled/openai-pooled.tsv + pp_13k.tsv);
                   pp_13k uses some older gene symbols (GBA -> GBA1), so symbols are renamed as in pg-1 step 5.
TigerAI support = verdict Strong / Very Strong (as in the manuscript and item #5).
Human support   = Minikel-style genetic support (pp_13k target_status; item #5 recomputation for new pairs).

Outputs (revision/item-01/results/):
  approval_pairs_scored.tsv     approval x gene pair with scores, source and justification file
  approvals_scored.tsv          approval level (any target supported)
  fda_coverage.tsv              each FDA novel approval (CDER list) -> found in Citeline approvals?
  hit_rates.tsv, step2_report.json
"""
import json
import sys
from pathlib import Path

PG1 = Path("../pg-1")
sys.path.insert(0, str(PG1))
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402
from math import comb  # noqa: E402


def fisher_exact(t):
    """Two-sided Fisher exact test on [[a, b], [c, d]] (sum of tables as or less likely); returns (OR, p)."""
    (a, b), (c, d) = t
    r1, c1, n = a + b, a + c, a + b + c + d
    denom = comb(n, c1)
    def pr(x):
        return comb(r1, x) * comb(n - r1, c1 - x) / denom
    p0 = pr(a)
    p = sum(q for x in range(max(0, c1 - (n - r1)), min(r1, c1) + 1) if (q := pr(x)) <= p0 * (1 + 1e-7))
    orr = (a * d) / (b * c) if b * c else float("inf")
    return orr, min(1.0, p)

from pipeline.step5_known_pairs import current_symbol_map  # noqa: E402

REPO = Path(__file__).resolve().parents[3]
ITEM = Path(__file__).resolve().parents[1]
RES = ITEM / "results"
SUPPORTED = {"Strong", "Very Strong"}
BROAD_MESH = {"Eye Diseases", "Neoplasms", "Cardiovascular diseases", "Cardiovascular Diseases", "Musculoskeletal Diseases",
              "Bacterial Infections", "Gastrointestinal Neoplasms", "Edema", "Graft Rejection"}


def load_scores() -> pd.DataFrame:
    new = pd.read_csv(REPO / "revision/item-05/results/compiled/post_cutoff_compiled.tsv", sep="\t")
    new = pd.DataFrame({
        "uid": new.uid, "source": "new", "verdict": new.verdict, "ICES": new.ICES, "HGC": new.HGC,
        "BIO_COH": new.BIO_COH, "FUNC_ANIMAL": new.FUNC_ANIMAL, "CONSISTENCY": new.CONSISTENCY,
        "human_supported": new.human_supported.astype(bool), "genetic_insight": new.genetic_insight,
        "similarity": new.similarity, "hist_phase": "", "gpt5_file": new.gpt5_file,
        "citeline_status_pair": new["Highest Status Reached"],
    })
    pooled = pd.read_csv(REPO / "result-compiled/openai-pooled.tsv", sep="\t")
    pp = pd.read_csv(PG1 / "data/reference/pp_13k.tsv", sep="\t", low_memory=False)
    pp = pp[pp.uid != "uid"]
    hist = pooled.rename(columns={"file_name": "uid"}).merge(
        pp[["uid", "target_status", "genetic_insight", "similarity", "hcat", "ccat"]], on="uid", how="left")
    hist = pd.DataFrame({
        "uid": hist.uid, "source": "historical", "verdict": hist.verdict, "ICES": hist.ICES, "HGC": hist.HGC,
        "BIO_COH": hist.BIO_COH, "FUNC_ANIMAL": hist.FUNC_ANIMAL, "CONSISTENCY": hist.CONSISTENCY,
        "human_supported": hist.target_status.eq("genetically supported target"),
        "genetic_insight": hist.genetic_insight, "similarity": hist.similarity,
        # pre-cutoff stage of the pair in Minikel's Pharmaprojects snapshot: ccat = highest phase reached (active or not)
        "hist_phase": hist.ccat.fillna("") + hist.hcat.isna().map({True: " (active)", False: " (ended)"}),
        "gpt5_file": [str(REPO / f"result/pooled/{u}.json") for u in hist.uid], "citeline_status_pair": "",
    })
    # pp_13k symbols -> current NCBI symbols (as pg-1 step 5)
    genes = set(hist.uid.str.rsplit("-", n=1).str[0])
    renamed, _ = current_symbol_map(genes)
    g, mesh = hist.uid.str.rsplit("-", n=1).str[0], hist.uid.str.rsplit("-", n=1).str[1]
    hist["uid"] = g.map(lambda s: renamed.get(s, s)) + "-" + mesh
    s = pd.concat([new, hist], ignore_index=True)
    s["gpt5_supported"] = s.verdict.isin(SUPPORTED)
    s["gi"] = s.genetic_insight.fillna("none").ne("none")
    assert not s.uid.duplicated().any(), "a pair is in both the 13k and post-cutoff sets"
    return s


def rate_row(label, sub, bg):
    """sub/bg: scored pair frames. Support rate in approvals vs all other scored pairs (Fisher)."""
    out = {"set": label, "approval_pairs": len(sub)}
    for col, name in [("gpt5_supported", "tigerai"), ("human_supported", "human")]:
        a, b = int(sub[col].sum()), int(bg[col].sum())
        n1, n2 = len(sub), len(bg)
        orr, p = fisher_exact([[a, n1 - a], [b, n2 - b]])
        out |= {f"{name}_n": a, f"{name}_pct": round(100 * a / n1, 1) if n1 else None,
                f"{name}_bg_pct": round(100 * b / n2, 1), f"{name}_enrich": round((a / n1) / (b / n2), 2) if n1 and b else None,
                f"{name}_OR": round(orr, 2), f"{name}_p": float(f"{p:.2g}")}
    return out


def prior_approvals() -> pd.DataFrame:
    """Earliest launch year (any country) of every launched/registered drug-disease in Citeline, as gene-MeSH
    pairs. Read from the per-country lines of the raw export: pg-1's step-2 table keeps one row per
    drug-disease whose Launch Year is not the earliest (ivacaftor / cystic fibrosis shows 2024, not 2012)."""
    from pipeline.step2_drug_disease import load_gene_map
    from pipeline.step4_mesh_pairs import load_mesh_map
    mesh, gmap = load_mesh_map(), load_gene_map()
    m = pd.read_parquet(PG1 / "data/interim/citeline-11182026/step1_merged.parquet",
                        columns=["Generic Drug Name", "Citeline Drug ID", "Drug Disease", "Current Status",
                                 "Launch Year", "Target Entrez Gene ID", "Drug Type"])
    m = m[~m["Drug Type"].astype(str).str.contains("Diagnostic", case=False, na=False)]
    rows = []
    for name, did, dis, st, ly, ent in zip(m["Generic Drug Name"], m["Citeline Drug ID"], m["Drug Disease"],
                                           m["Current Status"], m["Launch Year"], m["Target Entrez Gene ID"]):
        if pd.isna(dis) or pd.isna(ent):
            continue
        genes = {gmap.get(str(int(float(i))) if i.strip().replace(".", "").isdigit() else i.strip(), "")
                 for i in str(ent).split("\n")} - {""}
        first: dict[str, int] = {}
        for d, s_, y in zip(str(dis).split("\n"), str(st).split("\n"), str(ly).split("\n")):
            y = y.strip()
            if s_.strip() in ("Launched", "Registered") and y.isdigit():
                first[d.strip()] = min(first.get(d.strip(), 9999), int(y))
        for d, y in first.items():
            hit = mesh.lookup(d)[0]
            if hit:
                rows += [(f"{g}-{hit[0]}", did, name, y) for g in genes]
    return pd.DataFrame(rows, columns=["uid", "prior_id", "prior_drug", "prior_year"])


def main() -> None:
    scores = load_scores()
    pairs = pd.read_csv(RES / "us_approval_pairs.tsv", sep="\t")
    sp = pairs.merge(scores, on="uid", how="left")
    sp["scored"] = sp.verdict.notna()
    # novelty: was this gene-MeSH pair approved anywhere, for another drug, by 2023 (clearly pre-cutoff) or 2024?
    pa = prior_approvals().merge(sp[["uid", "citeline_id"]].drop_duplicates(), on="uid")
    # the same drug's earlier approval elsewhere counts too (delgocitinib: Japan 2020, US 2025); later years are concurrent
    pa = pa[pa.prior_year <= 2024]
    # a 2024 "prior" that is itself a post-cutoff US approval of the pair (e.g. revumenib, Nov 2024) is concurrent too
    post = set(zip(pairs.citeline_id.astype(str), pairs.uid))
    pa["prior_id"] = pa.prior_id.astype(str)
    pa = pa[~((pa.prior_year == 2024) & np.array([(i, u) in post for i, u in zip(pa.prior_id, pa.uid)], dtype=bool))]
    first = (pa.sort_values("prior_year").groupby(["uid", "citeline_id"])
             .agg(prior_first_year=("prior_year", "first"),
                  prior_drugs=("prior_drug", lambda x: "; ".join(list(dict.fromkeys(x))[:3])),
                  prior_n_drugs=("prior_drug", "nunique")).reset_index())
    sp = sp.merge(first, on=["uid", "citeline_id"], how="left")
    y = sp.prior_first_year.astype(float)
    # follow-on products: Citeline names biosimilars/generics/reformulations "<molecule>, <company or formulation>"
    sp["follow_on"] = sp.drug.str.contains(", ", regex=False)
    # organ-system-level MeSH terms are too broad to call a target-indication "pair" (e.g. Eye Diseases, Neoplasms);
    # Citeline's "..., unspecified" names are fine when they map to a specific term (Hypertension, Epilepsy)
    sp["vague_disease"] = sp.mesh_term.isin(BROAD_MESH)
    sp["pair_novelty"] = np.where(y.isna(), "first approval of pair", np.where(y <= 2023, "approved <=2023", "approved 2024"))
    # Minikel's snapshot (pre-2024) already records a launch for the pair -> known, whatever Citeline's mapping says
    sp.loc[sp.hist_phase.fillna("").str.startswith("Launched"), "pair_novelty"] = "approved <=2023"
    sp.to_csv(RES / "approval_pairs_scored.tsv", sep="\t", index=False)

    # approval level: any scored target supported
    key = ["drug", "disease"]
    g = sp[sp.scored].groupby(key)
    appr = pd.read_csv(RES / "us_approvals_post_cutoff.tsv", sep="\t")
    lvl = g.agg(n_scored=("uid", "size"), tigerai_any=("gpt5_supported", "any"), human_any=("human_supported", "any"),
                max_ICES=("ICES", "max"), sources=("source", lambda x: ",".join(sorted(set(x)))),
                gi_any=("gi", "any")).reset_index()
    appr = appr.merge(lvl, on=key, how="left")
    appr["n_scored"] = appr.n_scored.fillna(0).astype(int)
    appr.to_csv(RES / "approvals_scored.tsv", sep="\t", index=False)

    # hit rates. Unique pairs (a pair approved via two drugs counts once); background = all other scored pairs.
    up = sp[sp.scored].drop_duplicates("uid")
    rows = []
    for label, mask_sub, mask_bg in [
        ("all scored pairs", None, None),
        ("genetic-insight indications", "gi", "gi"),
        ("new pairs only", "new", "new"),
        ("historical pairs only", "historical", "historical"),
        ("single-target drugs", "single", None),
        ("pair first approved now (no earlier approval, any drug/country)", "novel", None),
        ("  ... excluding follow-on products and organ-level MeSH terms", "novel_clean", None),
        ("pair already approved <=2023 (any drug, any country)", "known", None),
    ]:
        sub, bg = up, scores[~scores.uid.isin(up.uid)]
        if mask_sub == "gi":
            sub, bg = sub[sub.gi], bg[bg.gi]
        elif mask_sub in ("new", "historical"):
            sub, bg = sub[sub.source == mask_sub], bg[bg.source == mask_sub]
        elif mask_sub == "single":
            sub = sub[sub.n_targets == 1]
        elif mask_sub == "novel":   # novelty is per approval; a pair counts as novel if any of its approvals is
            sub = sub[sub.uid.isin(sp.loc[sp.pair_novelty.eq("first approval of pair"), "uid"])]
        elif mask_sub == "novel_clean":   # + not a follow-on product, not an organ-system-level MeSH term
            ok = sp.pair_novelty.eq("first approval of pair") & ~sp.follow_on & ~sp.vague_disease
            sub = sub[sub.uid.isin(sp.loc[ok, "uid"])]
        elif mask_sub == "known":
            sub = sub[~sub.uid.isin(sp.loc[sp.pair_novelty.ne("approved <=2023"), "uid"])]
        rows.append(rate_row(label, sub, bg))
    a = appr[appr.n_scored > 0]
    rows.append({"set": "approval level (any target)", "approval_pairs": len(a),
                 "tigerai_n": int(a.tigerai_any.sum()), "tigerai_pct": round(100 * a.tigerai_any.mean(), 1),
                 "human_n": int(a.human_any.sum()), "human_pct": round(100 * a.human_any.mean(), 1)})
    hr = pd.DataFrame(rows)
    hr.to_csv(RES / "hit_rates.tsv", sep="\t", index=False)

    # FDA CDER novel approvals -> Citeline coverage (match on first word of the ingredient)
    fda = pd.read_csv(ITEM / "data/fda_novel_approvals_post_cutoff.tsv", sep="\t")
    allappr = pd.read_csv(RES / "us_approvals_post_cutoff.tsv", sep="\t")
    names = allappr.drug.str.lower()
    def find(ing):
        stem = ing.lower().split(",")[0].split(" and ")[0].split()[0].split("-")[0]
        hit = allappr[names.str.startswith(stem)]
        return pd.Series({"in_citeline_approvals": len(hit) > 0, "citeline_rows": len(hit),
                          "with_target": bool((hit.n_targets > 0).any()) if len(hit) else False,
                          "scored": bool(appr[appr.drug.str.lower().str.startswith(stem)].n_scored.gt(0).any())})
    fda = pd.concat([fda, pd.DataFrame([find(i) for i in fda.ingredient])], axis=1)
    fda.to_csv(RES / "fda_coverage.tsv", sep="\t", index=False)

    rep = {
        "approval_rows": len(appr), "approvals_with_target": int((appr.n_targets > 0).sum()),
        "approvals_with_scored_pair": int((appr.n_scored > 0).sum()),
        "pairs": len(sp), "unique_pairs": int(sp.uid.nunique()), "unique_scored_pairs": len(up),
        "unique_unscored_pairs": int(sp[~sp.scored].uid.nunique()),
        "scored_by_source": up.source.value_counts().to_dict(),
        "fda_novel": len(fda), "fda_in_citeline": int(fda.in_citeline_approvals.sum()),
        "fda_scored": int(fda.scored.sum()),
    }
    (RES / "step2_report.json").write_text(json.dumps(rep, indent=2))
    print(json.dumps(rep, indent=2))
    print(hr.to_string())


if __name__ == "__main__":
    main()
