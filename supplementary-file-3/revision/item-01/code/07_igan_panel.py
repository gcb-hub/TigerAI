"""Single-disease panel for R1 comment 1 (roadmap point 3): IgA nephropathy (MeSH D005922), C3G as a companion.

Every gene-IgAN pair TigerAI has scored (13k cohort + item #5 post-cutoff pairs), ranked by ICES, next to:
  - Citeline drug programmes for IgAN (snapshot 18 Nov 2026), best status per drug, any country and USA;
  - FDA events after GPT-5's cutoff (verified 2026-11-28, see 06_r1q1_examples.py);
  - human curation (Minikel-style support) and the strongest IgAN GWAS record in Minikel's association table
    (p, L2G share), which shows *why* curation calls a pair unsupported;
  - item #4 independent check (13k pairs only) and TigerAI's own words for the key pairs.
No model calls; free and offline. Run with the pg-1 venv.
Outputs: results/igan_panel/{igan_panel.tsv, c3g_panel.tsv, igan_drugs.tsv, excerpts.md}
"""
import gzip
import json
import sys
from pathlib import Path

import pandas as pd

REPO = Path(__file__).resolve().parents[3]
PG1 = Path("../pg-1")
sys.path.insert(0, str(PG1))
from pipeline.step2_drug_disease import load_gene_map  # noqa: E402

OUT = REPO / "revision/item-01/results/igan_panel"
DISEASES = {"D005922": ("Berger's disease", "Glomerulonephritis, IGA"), "D005921": ("C3 Glomerulopathy", "Glomerulonephritis")}
ORDER = ["Launched", "Registered", "Pre-registration", "Phase III Clinical Trial", "Phase II Clinical Trial",
         "Phase I/II Clinical Trial", "Phase I Clinical Trial", "Preclinical", "No Development Reported",
         "Discontinued", "Suspended", "Withdrawn"]
SHORT = {"Launched": "Launched", "Registered": "Registered", "Pre-registration": "Pre-reg",
         "Phase III Clinical Trial": "Ph III", "Phase II Clinical Trial": "Ph II", "Phase I/II Clinical Trial": "Ph I/II",
         "Phase I Clinical Trial": "Ph I", "Preclinical": "Preclin", "No Development Reported": "NDR",
         "Discontinued": "Disc", "Suspended": "Susp", "Withdrawn": "Withdrawn"}
# post-cutoff FDA events, verified against FDA / company sources 2026-11-28 (see 06_r1q1_examples.py FDA_CHECK)
FDA_EVENTS = {
    ("TNFSF13", "D005922"): "sibeprenlimab 2025-11-25 (first APRIL drug); atacicept 2026-07-07",
    ("TNFSF13B", "D005922"): "atacicept 2026-07-07 (APRIL+BAFF; APRIL already approved via sibeprenlimab)",
    ("C5", "D005922"): "ravulizumab 2026-10-21 (accelerated)",
    ("EDNRA", "D005922"): "atrasentan 2025-04-02 (not first: sparsentan EDNRA/AGTR1 2023)",
    ("CFB", "D005922"): "none new: iptacopan IgAN accelerated 2024-08-07 (pre-cutoff); full approval 2026-07-16",
    ("C3", "D005921"): "pegcetacoplan 2025-07-28 (first C3 drug in C3G)",
    ("CFB", "D005921"): "iptacopan 2025-03-20 (first C3G therapy)",
}
KEY_PAIRS = ["CFH-D005922", "TNFSF13-D005922", "C5-D005922", "TNFSF13B-D005922", "CFB-D005922", "EDNRA-D005922",
             "CFH-D005921"]


def lines(v):
    return [p.strip() for p in str(v).split("\n")] if pd.notna(v) else []


def best(statuses):
    return min(statuses, key=lambda s: ORDER.index(s) if s in ORDER else 99) if statuses else ""


def citeline_drugs():
    gm = load_gene_map()
    m = pd.read_parquet(PG1 / "data/interim/citeline-11182026/step1_merged.parquet",
                        columns=["Generic Drug Name", "Drug Disease", "Drug Country", "Current Status",
                                 "Target Entrez Gene ID", "Mechanism Of Action"])
    names = {v[0]: k for k, v in DISEASES.items()}
    acc = {}
    for r in m.itertuples(index=False):
        dis, st, ct = lines(r[1]), lines(r[3]), lines(r[2])
        for i, d in enumerate(dis):
            if d not in names:
                continue
            ids = [g.strip() for g in str(r[4]).replace(";", "\n").split("\n") if g.strip() and g.strip() != "nan"]
            e = acc.setdefault((names[d], r[0]), {"genes": [gm.get(g, g) for g in ids], "moa": r[5], "all": set(), "us": set()})
            s = st[i] if i < len(st) else ""
            e["all"].add(s)
            if i < len(ct) and ct[i] == "USA":
                e["us"].add(s)
    rows = [{"mesh_id": k[0], "drug": k[1], "genes": ",".join(e["genes"]), "moa": e["moa"],
             "best_status": best(e["all"]), "us_status": best(e["us"])} for k, e in acc.items()]
    return pd.DataFrame(rows)


def scores():
    k = pd.read_csv(REPO / "revision/item-07/results/pairs_13k.tsv", sep="\t", low_memory=False)
    k = k[k.indication_mesh_id.isin(DISEASES)]
    k = pd.DataFrame({"uid": k.uid, "gene": k.gene, "mesh_id": k.indication_mesh_id, "source": "13k",
                      "verdict": k.verdict, "ICES": k.ICES, "HGC": k.HGC, "BIO_COH": k.BIO_COH,
                      "FUNC_ANIMAL": k.FUNC_ANIMAL, "CONSISTENCY": k.CONSISTENCY, "human_supported": k.HUMAN,
                      "file": [str(REPO / f"result/pooled/{u}.json") for u in k.uid]})
    p = pd.read_csv(REPO / "revision/item-05/results/compiled/post_cutoff_compiled.tsv", sep="\t", low_memory=False)
    p = p[p.indication_mesh_id.isin(DISEASES)]
    p = pd.DataFrame({"uid": p.uid, "gene": p.gene, "mesh_id": p.indication_mesh_id, "source": "post-cutoff",
                      "verdict": p.verdict, "ICES": p.ICES, "HGC": p.HGC, "BIO_COH": p.BIO_COH,
                      "FUNC_ANIMAL": p.FUNC_ANIMAL, "CONSISTENCY": p.CONSISTENCY,
                      "human_supported": p.human_supported.astype(bool), "file": p.gpt5_file})
    return pd.concat([k, p], ignore_index=True)


def gwas_records():
    """Strongest human-genetics record per gene at the exact indication in Minikel's association table."""
    rows = []
    with gzip.open(REPO / "genetic_support-main/data/assoc.tsv.gz", "rt") as fh:
        hdr = fh.readline().rstrip("\n").split("\t")
        ix = {h: i for i, h in enumerate(hdr)}
        for line in fh:
            f = line.rstrip("\n").split("\t")
            if f[ix["mesh_id"]] in DISEASES:
                rows.append({"gene": f[ix["gene"]], "mesh_id": f[ix["mesh_id"]], "src": f[ix["source"]],
                             "pval": pd.to_numeric(f[ix["pval"]], errors="coerce"),
                             "l2g_share": pd.to_numeric(f[ix["l2g_share"]], errors="coerce"),
                             "pic_h4": pd.to_numeric(f[ix["pic_h4"]], errors="coerce"), "year": f[ix["year"]]})
    a = pd.DataFrame(rows)
    a = a.sort_values("pval").groupby(["gene", "mesh_id"], as_index=False).first()
    a["db_genetics"] = a.apply(lambda r: f"{r.src} p={r.pval:.0e}, L2G share {r.l2g_share:.2f} ({r.year})"
                               if pd.notna(r.l2g_share) else f"{r.src} p={r.pval:.0e} ({r.year})", axis=1)
    return a[["gene", "mesh_id", "db_genetics"]]


def indep_check():
    t = pd.read_csv(REPO / "revision/item-04/results/type_comparison.tsv", sep="\t")
    t = t[t.uid.str.endswith(tuple(f"-{m}" for m in DISEASES))]
    lab = t[t.status.isin(["recalled", "model_denied", "not_mentioned"]) & t.type.ne("animal")]
    return lab.groupby("uid").apply(lambda g: "; ".join(f"{r.type}: {r.status}" for r in g.itertuples()),
                                    include_groups=False).rename("indep_check_human_genetics").reset_index()


def answer(path):
    d = json.load(open(path))
    for o in d["response"]["output"]:
        if o.get("type") == "message":
            return json.loads(o["content"][0]["text"])


def main():
    OUT.mkdir(parents=True, exist_ok=True)
    drugs = citeline_drugs()
    drugs = drugs[drugs.best_status.ne("Preclinical")]
    drugs.sort_values(["mesh_id", "genes", "best_status"]).to_csv(OUT / "igan_drugs.tsv", sep="\t", index=False)

    s = scores().merge(gwas_records(), on=["gene", "mesh_id"], how="left").merge(indep_check(), on="uid", how="left")
    per_gene = []
    for r in s.itertuples():
        d = drugs[(drugs.mesh_id == r.mesh_id) & drugs.genes.str.split(",").map(lambda g: r.gene in g)]
        per_gene.append({
            "uid": r.uid,
            "best_status_any_drug": SHORT.get(best(set(d.best_status)), ""),
            "drugs": "; ".join(f"{x.drug} ({SHORT.get(x.best_status, x.best_status)})"
                               for x in d.sort_values("best_status", key=lambda c: c.map(lambda v: ORDER.index(v) if v in ORDER else 99)).itertuples()),
            "post_cutoff_fda": FDA_EVENTS.get((r.gene, r.mesh_id), ""),
        })
    s = s.merge(pd.DataFrame(per_gene), on="uid")
    s = s.sort_values(["mesh_id", "ICES", "HGC"], ascending=[False, False, False])
    s["rank"] = s.groupby("mesh_id").ICES.rank(ascending=False, method="min").astype(int)
    cols = ["rank", "gene", "source", "verdict", "ICES", "HGC", "BIO_COH", "FUNC_ANIMAL", "CONSISTENCY",
            "human_supported", "db_genetics", "indep_check_human_genetics", "best_status_any_drug", "post_cutoff_fda", "drugs"]
    for mid, name in [("D005922", "igan_panel.tsv"), ("D005921", "c3g_panel.tsv")]:
        s.loc[s.mesh_id == mid, cols].to_csv(OUT / name, sep="\t", index=False)

    # TigerAI's own words for the key pairs
    md = ["# TigerAI excerpts for the IgAN / C3G panel", "",
          "Verbatim from the stored GPT-5 outputs (manuscript prompt, no web, no tools). Citations are as the model gave",
          "them and are NOT verified here; see the panel README for checked sources.", ""]
    for uid in KEY_PAIRS:
        r = s[s.uid == uid].iloc[0]
        a = answer(r.file)
        md += [f"## {uid} - {a['verdict']} (ICES {a['scores']['ICES']}, HGC {a['scores']['HGC']}; source {r.source})", ""]
        for ch in ("HGC", "CONSISTENCY"):
            for e in a["evidence"][ch][:3]:
                md.append(f"- *{ch}:* {e['summary']}  \n  cited: `{e['citation'][:160]}`")
        md += ["", f"*Integration:* {a['evidence']['ICES']['integration_summary']}", ""]
    (OUT / "excerpts.md").write_text("\n".join(md))

    pd.set_option("display.width", 250)
    pd.set_option("display.max_colwidth", 60)
    for mid in DISEASES:
        print(f"\n=== {DISEASES[mid][1]}")
        print(s.loc[s.mesh_id == mid, ["rank", "gene", "source", "verdict", "ICES", "HGC", "human_supported",
                                       "db_genetics", "best_status_any_drug", "post_cutoff_fda"]].to_string(index=False))


if __name__ == "__main__":
    main()
