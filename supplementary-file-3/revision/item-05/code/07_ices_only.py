"""
Item #5 follow-up -- what evidence drives the pairs that GPT-5 ICES supports but human curation does not?

Groups (supported = verdict Strong/Very Strong; human = Minikel target_status):
  POST ICES-only  (post-cutoff primary cohort, n = 285; I->Launch RS 0.95)
  POST both       (post-cutoff primary cohort, n = 126; RS 2.95)
  13k ICES-only   (manuscript cohort, n = 436; RS 2.63 in item #6)
  13k both        (manuscript cohort, n = 685)

Per pair, from the GPT-5 JSON:
  * sub-scores; human-genetics evidence class, assigned by regex over the HGC evidence summaries
    plus the "Human genetics" rows of the evidence_register (classes are not exclusive):
      somatic   somatic / tumour / COSMIC / Cancer Gene Census / IntOGen / TCGA / driver / amplification / fusion
      mendelian Mendelian / monogenic / OMIM / ClinVar / pathogenic / familial / syndrome / de novo
      gwas      GWAS / genome-wide / credible set / fine-mapping / lead variant
      qtl_mr    QTL / colocalization / Mendelian randomization / TWAS / PWAS
      burden    burden / exome / Genebass / rare variant / loss-of-function carriers
  * biology-driven = HGC < 3 (support carried by BIO_COH / FUNC_ANIMAL)
  * manuscript flags from code-zz/code/extract.py (database mentions; drug/trial keywords in the
    reasoning summaries) plus the same drug/trial keyword check on the final JSON text
From Minikel's data: best similarity of any association of the gene to the indication
  (none / < 0.5 / 0.5-0.8); therapy area (oncology).
Indication breadth: shallowest depth of the indication in the MeSH disease tree (C / F03 branches,
  genetic_support-main/data/mesh_tree.tsv); broad = depth <= 2 (e.g. Neoplasms, Inflammation, Autoimmune Diseases).
Outcome: launched (I->Launch success).

Writes results/ices_only/: features.tsv, group_profile.tsv, launch_by_class.tsv, examples.tsv, summary.md
"""
import importlib.util
import json
import re
from pathlib import Path

import numpy as np
import pandas as pd

ITEM = Path(__file__).resolve().parents[1]
ROOT = ITEM.parents[1]
OUT = ITEM / "results" / "ices_only"
SUP = {"Strong", "Very Strong"}

_sp = importlib.util.spec_from_file_location("extract", ROOT / "code-zz" / "code" / "extract.py")
ex = importlib.util.module_from_spec(_sp)
_sp.loader.exec_module(ex)

CLASSES = {
    "somatic": r"somatic|tumou?r|COSMIC|Cancer Gene Census|\bCGC\b|IntOGen|TCGA|driver|amplif|fusion",
    "mendelian": r"Mendelian(?! randomi)|monogenic|OMIM|ClinVar|pathogenic|familial|syndrome|de novo",
    "gwas": r"GWAS|genome-wide|credible set|fine-map|lead (SNP|variant)",
    "qtl_mr": r"QTL|coloc|Mendelian randomi[sz]ation|\bMR\b|TWAS|PWAS",
    "burden": r"burden|exome|Genebass|rare variant|loss-of-function carriers|LoF carriers",
}


def features(path):
    j = json.loads(Path(path).read_text())
    msg = ex.extract_output_text(j)
    a = json.loads(msg)
    hg_txt = " ".join(e.get("summary", "") for e in a["evidence"].get("HGC", []))
    hg_txt += " " + " ".join(f"{r.get('id_or_url','')} {r.get('trait_or_tissue','')} {r.get('notes','')}"
                             for r in a.get("evidence_register", []) if r.get("source_type") == "Human genetics")
    reg = pd.Series([r.get("source_type") for r in a.get("evidence_register", [])]).value_counts()
    summ = "\n".join(ex.extract_summary_texts(j))
    f = {f"cls_{k}": bool(re.search(v, hg_txt, re.I)) for k, v in CLASSES.items()}
    f.update({k: float(a["scores"][k]) for k in ["HGC", "BIO_COH", "FUNC_ANIMAL", "CONSISTENCY", "ICES"]})
    f.update({f"db_{k}": v for k, v in ex.check_database_patterns(msg).items() if k in ("OTG", "CGC", "IG", "MR", "QTL", "BASS_BURDEN", "KNOCK")})
    f.update(drug_kw_reasoning=ex.contains_drug_trial_info(summ) if summ else False,
             has_reasoning_summary=bool(summ),
             drug_kw_output=ex.contains_drug_trial_info(msg),
             n_register=int(reg.sum()), n_reg_human=int(reg.get("Human genetics", 0)),
             verdict=a["verdict"], notes=a.get("notes", ""))
    return f


def sim_bucket(s):
    return np.select([pd.isna(s), s < 0.5, s < 0.8], ["no association for gene", "best sim < 0.5", "best sim 0.5-0.8"], "supported (>= 0.8)")


def main():
    OUT.mkdir(parents=True, exist_ok=True)
    indic = pd.read_csv(ROOT / "genetic_support-main" / "data" / "indic.tsv", sep="\t").set_index("indication_mesh_id")

    # post-cutoff primary cohort
    d = pd.read_csv(ITEM / "results" / "compiled" / "post_cutoff_compiled.tsv", sep="\t", low_memory=False)
    d = d[(d.genetic_insight != "none") & d.phase_main.notna()].copy()
    d["ICESb"], d["H"] = d.verdict.isin(SUP), d.human_supported.astype(str).eq("True")
    d["launched"] = d.phase_main.eq("Launched")
    d["outcome"] = np.where(d.launched, "launched", np.where(d["Current Development Status"].eq("historical"), "ended", "active"))
    d["file"] = d.gpt5_file
    post = d.assign(cohort="post-cutoff")[["uid", "gene", "indication_mesh_id", "indication_mesh_term", "ICESb", "H",
                                            "similarity", "launched", "outcome", "file", "cohort", "gpt5_source"]]

    # 13k manuscript cohort
    pp = pd.read_csv(ROOT / "data" / "pp_13k.tsv", sep="\t", low_memory=False)
    pooled = pd.read_csv(ROOT / "result-compiled" / "openai-pooled.tsv", sep="\t").rename(columns={"file_name": "uid"})
    k = pp.merge(pooled[["uid", "verdict"]], on="uid")
    k["ICESb"], k["H"] = k.verdict.isin(SUP), k.target_status.eq("genetically supported target")
    k["launched"] = k.ccat.eq("Launched")
    k["outcome"] = np.where(k.launched, "launched", np.where(k.hcat.notna(), "ended", "active"))
    k["file"] = [str(ROOT / "result" / "pooled" / f"{u}.json") for u in k.uid]
    k["gpt5_source"] = "streaming_2025"
    old = k.assign(cohort="13k")[post.columns]

    a = pd.concat([post, old], ignore_index=True)
    a = a[a.ICESb].copy()
    a["group"] = a.cohort + " | " + np.where(a.H, "both", "ICES-only")
    a["oncology"] = a.indication_mesh_id.map(indic.areas).fillna("").str.contains("oncology")
    a["minikel_proximity"] = sim_bucket(a.similarity)
    t = pd.read_csv(ROOT / "genetic_support-main" / "data" / "mesh_tree.tsv", sep=r"\s+", header=None, names=["mesh", "tree"])
    t = t[t.tree.str.startswith(("C", "F03"))]
    depth = t.assign(dep=t.tree.str.count(r"\.") + 1).groupby("mesh").dep.min()
    a["mesh_depth"] = a.indication_mesh_id.map(depth)
    a["broad_indication"] = a.mesh_depth <= 2
    F = pd.DataFrame([features(f) for f in a.file], index=a.index)
    a = pd.concat([a, F], axis=1)
    a["biology_driven"] = a.HGC < 3
    a["primary_class"] = np.select(
        [a.cls_somatic & a.oncology, a.cls_mendelian & ~a.cls_gwas, a.cls_gwas | a.cls_qtl_mr | a.cls_burden],
        ["somatic (cancer)", "Mendelian / rare germline", "common-variant / QTL / MR / burden"], "none of these")
    a.drop(columns=["notes"]).to_csv(OUT / "features.tsv", sep="\t", index=False)

    order = ["post-cutoff | ICES-only", "post-cutoff | both", "13k | ICES-only", "13k | both"]
    g = a.groupby("group")
    prof = pd.DataFrame({
        "n": g.size(),
        "launched (%)": g.launched.mean() * 100,
        "oncology indication (%)": g.oncology.mean() * 100,
        "broad indication, MeSH depth<=2 (%)": g.broad_indication.mean() * 100,
        "HGC mean": g.HGC.mean(), "BIO_COH mean": g.BIO_COH.mean(), "FUNC_ANIMAL mean": g.FUNC_ANIMAL.mean(),
        "CONSISTENCY mean": g.CONSISTENCY.mean(), "ICES mean": g.ICES.mean(),
        "Very Strong (%)": g.verdict.apply(lambda s: (s == "Very Strong").mean() * 100),
        "biology-driven, HGC<3 (%)": g.biology_driven.mean() * 100,
        **{f"class: {c} (%)": g[f"cls_{c}"].mean() * 100 for c in CLASSES},
        **{f"primary: {c} (%)": g.primary_class.apply(lambda s, c=c: (s == c).mean() * 100)
           for c in ["somatic (cancer)", "Mendelian / rare germline", "common-variant / QTL / MR / burden", "none of these"]},
        **{f"Minikel: {c} (%)": g.minikel_proximity.apply(lambda s, c=c: (s == c).mean() * 100)
           for c in ["no association for gene", "best sim < 0.5", "best sim 0.5-0.8"]},
        "human-genetics register entries (mean)": g.n_reg_human.mean(),
        "has reasoning summary (%)": g.has_reasoning_summary.mean() * 100,
        "drug/trial keywords in reasoning (%)": g.drug_kw_reasoning.mean() * 100,
        "drug/trial keywords in final JSON (%)": g.drug_kw_output.mean() * 100,
    }).T[order]
    prof.round(1).to_csv(OUT / "group_profile.tsv", sep="\t")

    lb = []
    for grp in ["post-cutoff | ICES-only", "13k | ICES-only"]:
        s = a[a.group == grp]
        for col in ["primary_class", "minikel_proximity", "oncology", "broad_indication", "biology_driven", "verdict"]:
            t = s.groupby(col).launched.agg(["size", "sum", "mean"]).reset_index().rename(
                columns={col: "level", "size": "n", "sum": "launched", "mean": "launch_rate"})
            t.insert(0, "feature", col); t.insert(0, "group", grp)
            lb.append(t)
    lb = pd.concat(lb)
    lb["level"] = lb.level.astype(str)
    lb.to_csv(OUT / "launch_by_class.tsv", sep="\t", index=False)

    s = a[a.group == "post-cutoff | ICES-only"].sort_values(["launched", "ICES"], ascending=False)
    s[["uid", "indication_mesh_term", "verdict", "ICES", "HGC", "BIO_COH", "FUNC_ANIMAL", "primary_class",
       "minikel_proximity", "oncology", "outcome", "gpt5_source", "notes"]].to_csv(OUT / "examples.tsv", sep="\t", index=False)

    with open(OUT / "summary.md", "w") as fh:
        fh.write("# ICES-only pairs: evidence profile\n\n")
        fh.write(prof.round(1).to_markdown() + "\n\n## Launch rate within ICES-only pairs\n\n")
        fh.write(lb.round(3).to_markdown(index=False) + "\n")
    pd.set_option("display.width", 250)
    print(prof.round(1).to_string())
    print(lb.round(3).to_string(index=False))


if __name__ == "__main__":
    main()
