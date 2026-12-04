"""Step 4 — summarise the no-LLM layers into results/SUMMARY.md (no network)."""
import re
import sys

import pandas as pd

from common import RESULTS

pd.set_option("display.width", 200)
R = lambda f: pd.read_csv(RESULTS / f, sep="\t", dtype=str, keep_default_na=False)

out = R("outputs.tsv")
l0, l1, l2, l4 = R("L0_outputs.tsv"), R("L1_outputs.tsv"), R("L2_refs.tsv"), R("L4_claims.tsv")
refs = R("refs.tsv")

out["ICES_f"] = pd.to_numeric(out["ICES"], errors="coerce")
out["supported"] = out["ICES_f"] >= 4
sup = out.set_index(["pair", "run"])["supported"]

# flips between runs
piv = out.pivot(index="pair", columns="run", values="supported")
flips = set(piv.index[piv["stream"] != piv["batch"]])
ever = set(piv.index[piv["stream"] | piv["batch"]])

lines = []
P = lines.append


def pct(x, n):
    return f"{x:,} / {n:,} ({100 * x / n:.1f}%)" if n else "0"


def md(df):
    return df.to_markdown() if hasattr(df, "to_markdown") else "```\n" + df.to_string() + "\n```"


P("# Item #3 — no-LLM verification layers: results on all existing outputs\n")
P(f"Outputs: {len(out):,} (streaming {sum(out.run == 'stream'):,}, batch {sum(out.run == 'batch'):,}); "
  f"claims: {len(l4):,}; references: {len(l2):,}. "
  f"Supported (ICES ≥ 4): streaming {int(out[out.run == 'stream'].supported.sum()):,}, "
  f"batch {int(out[out.run == 'batch'].supported.sum()):,}. Flip pairs: {len(flips):,} of {len(ever):,} ever-supported.\n")

# ---------------- L0
P("## L0 — internal consistency\n")
n = len(l0)
P(f"- verdict outside its ICES band: {pct(int((l0.verdict_band_ok == '0').sum()), n)}")
P(f"- subscores out of 0–6: {pct(int((l0.scores_in_range == '0').sum()), n)}")
fr = pd.to_numeric(l0.register_match_frac, errors="coerce")
P(f"- evidence register covers < 50% of cited references: {pct(int((fr < 0.5).sum()), n)}; "
  f"covers 100%: {pct(int((fr == 1).sum()), n)}; median coverage {fr.median():.2f}\n")

# ---------------- L1
P("## L1 — did the model assess the asked condition? (deterministic screen only)\n")
l1 = l1.merge(out[["pair", "run", "supported"]], on=["pair", "run"])
n = len(l1)
hit = l1.L1_flag == "possible_reinterpretation"
P(f"- text signals a reinterpretation of the indication: {pct(int(hit.sum()), n)}")
P(f"  - asked term is a MeSH sign/symptom (C23): {pct(int((hit & (l1.is_sign_symptom_C23 == '1')).sum()), int((l1.is_sign_symptom_C23 == '1').sum()))}")
P(f"  - other terms: {pct(int((hit & (l1.is_sign_symptom_C23 != '1')).sum()), int((l1.is_sign_symptom_C23 != '1').sum()))}")
P(f"  - among supported outputs: {pct(int((hit & l1.supported).sum()), int(l1.supported.sum()))}")
P("- This is a screen: a regex finds phrases like 'we interpret X as'. Confirming whether the condition "
  "actually changed needs the (billed) L1 LLM step.\n")

# ---------------- L2
P("## L2 — citation check\n")
P("### All references by status\n")
P(md(l2.status.value_counts().to_frame("n").assign(pct=lambda d: (100 * d.n / d.n.sum()).round(1))))
P("")
g = l2[l2.kind.isin(["gene_page", "omim"]) & (l2.status == "resolved")]
P("### Gene identity of resolved gene pages and OMIM entries\n")
tab = pd.crosstab(g.source, g.gene_relation, margins=True)
tab = tab.loc[tab.sort_values("All", ascending=False).index[:20]]
P(md(tab))
P("")
def _idtype(x):
    if x.startswith("SYM:") or not re.match(r"^(ENS|HGNC:|NCBIGene:|UniProt:|MGI:)", x):
        return "gene symbol in URL"
    return {"ENSG": "Ensembl ID", "ENSP": "Ensembl ID", "HGNC": "HGNC ID", "NCBI": "NCBI Gene ID",
            "UniP": "UniProt accession", "MGI:": "MGI ID"}[x[:4]]


gp = g[g.kind == "gene_page"].assign(idtype=lambda d: d.ident.map(_idtype))
idt = gp.groupby("idtype").gene_relation.agg(n="size", pct_wrong_gene=lambda s: round(100 * s.isin(
    ["other_gene", "related_gene"]).mean(), 1))
om = g[g.kind == "omim"]
idt.loc["OMIM number"] = [len(om), round(100 * om.gene_relation.isin(["other_gene", "related_gene"]).mean(), 1)]
P("\n### Wrong-gene rate by how the gene is identified in the citation\n")
P(md(idt.sort_values("pct_wrong_gene")))
P("")
P(f"- URL ID and gene name disagree (e.g. HPA `ENSG…-SYMBOL`): {int(l2.detail.str.startswith('id_symbol_conflict').sum()):,}")
lit = l2[l2.kind.isin(["pmid", "doi"])]
P(f"\n### Literature (PubMed IDs and DOIs): {len(lit):,} references\n")
P(md(pd.crosstab(lit.kind, lit.status, margins=True)))
lr = lit[lit.status.isin(["resolved", "retracted"])]
uq = lit.assign(i=lit.ident.str.lower()).drop_duplicates(["kind", "i"])
P("\nDistinct identifiers: " + "; ".join(
    f"{k}: {pct(int((uq[uq.kind == k].status == 'not_found').sum()), int((uq.kind == k).sum()))} not found"
    for k in ["doi", "pmid"]))
P(f"\n- resolved papers that mention the gene (symbol or alias) in title/abstract: "
  f"{pct(int((lr.gene_relation == 'gene_mentioned').sum()), len(lr))}")
P("\n### Is the cited paper on topic? (resolved PubMed/DOI references)\n")
P("gene = gene symbol/alias in title or abstract; disease = a disease MeSH heading of the paper has Minikel "
  "similarity ≥ 0.8 to the asked indication; off_topic = neither, and no disease heading with similarity ≥ 0.3; "
  "no_text = no abstract and no MeSH available.\n")
P(md(pd.crosstab(lr.topic, lr.kind, margins=True)))
P("")
pw = l2[l2.kind == "pathway"]
P(f"- Reactome pathways that actually contain the gene: "
  f"{pct(int((pw.gene_relation == 'gene_in_pathway').sum()), int((pw.status == 'resolved').sum()))}\n")

# per output
bad = l2[l2.gene_relation.isin(["other_gene", "related_gene"])].groupby(["pair", "run"]).size()
nf = l2[(l2.status == "not_found")].groupby(["pair", "run"]).size()
o2 = out[["pair", "run", "supported"]].set_index(["pair", "run"])
o2["wrong_gene_refs"] = bad.reindex(o2.index).fillna(0)
o2["not_found_refs"] = nf.reindex(o2.index).fillna(0)
ot = l2[l2.topic == "off_topic"].groupby(["pair", "run"]).size()
o2["off_topic_refs"] = ot.reindex(o2.index).fillna(0)
P("### Per output\n")
for lab, m in [("all outputs", o2.index == o2.index), ("supported", o2.supported), ("not supported", ~o2.supported)]:
    s = o2[m]
    P(f"- {lab}: ≥1 reference pointing to another gene's record {pct(int((s.wrong_gene_refs > 0).sum()), len(s))}; "
      f"≥1 literature/OMIM reference not found {pct(int((s.not_found_refs > 0).sum()), len(s))}; "
      f"≥1 off-topic paper {pct(int((s.off_topic_refs > 0).sum()), len(s))}; "
      f"any of the three {pct(int(((s.wrong_gene_refs + s.not_found_refs + s.off_topic_refs) > 0).sum()), len(s))}")
P("")

# ---------------- L4
P("## L4 — relevance of each claim to the asked pair\n")
P("Best label per claim (refs to another gene, not-found refs and search pages excluded first). "
  "'matches_indication' = a cited record's disease maps to MeSH with Minikel similarity ≥ 0.8.\n")
P(md(pd.crosstab(l4.relevance, l4.section, margins=True)))
P("")
hgc = l4[l4.section == "HGC"]
anch = hgc.groupby(["pair", "run"]).relevance.agg(lambda s: "verified_anchor" if (s == "matches_indication").any()
                                                  else ("needs_L3" if s.isin(["gene_page_phenotype_unspecified",
                                                                              "phenotype_unmapped"]).any()
                                                        else "no_anchor"))
o4 = out.set_index(["pair", "run"])[["supported"]].join(anch.rename("hgc_anchor")).fillna({"hgc_anchor": "no_anchor"})
P("### Human-genetics anchor per output (HGC section)\n")
P("- verified_anchor: ≥1 HGC claim cites a record whose disease matches the indication (sim ≥ 0.8)")
P("- needs_L3: none verified, but ≥1 HGC claim cites a gene–phenotype page whose phenotype the URL doesn't name")
P("- no_anchor: neither\n")
P(md(pd.crosstab(o4.hgc_anchor, o4.supported.map({True: "supported", False: "not supported"}), margins=True)))
P("")

# ---------------- flips
P("## The flip pairs (streaming vs batch disagree on ICES ≥ 4)\n")
fl = o2.reset_index()
fl = fl[fl.pair.isin(flips)]
fl = fl.merge(o4.reset_index(), on=["pair", "run", "supported"])
P(md(fl.groupby("supported").agg(n=("pair", "size"), mean_wrong_gene_refs=("wrong_gene_refs", "mean"),
                                 with_wrong_gene=("wrong_gene_refs", lambda s: (s > 0).mean()),
                                 verified_anchor=("hgc_anchor", lambda s: (s == "verified_anchor").mean())).round(2)))
P("")

# ---------------- leakage audit
P("## Leakage audit (drug / trial sources cited)\n")
drug_host = re.compile(r"guidetopharmacology|chembl|drugbank|clinicaltrials\.gov|fda\.gov|ema\.europa|dailymed|"
                       r"pharmgkb|drugs\.com|platform\.opentargets\.org/drug", re.I)
dh = refs[refs.raw.str.contains(drug_host)]
P(f"- references to drug/trial databases: {len(dh):,} in {dh.groupby(['pair', 'run']).ngroups:,} outputs")
P(md(dh.raw.str.extract(r"https?://(?:www\.)?([^/]+)")[0].value_counts().head(10).to_frame("n")))
ct = l2[l2.detail.str.contains(r"Clinical Trial|Randomized Controlled Trial", regex=True)]
P(f"\n- cited papers whose PubMed publication type is a clinical trial / RCT: {len(ct):,} references "
  f"in {ct.groupby(['pair', 'run']).ngroups:,} outputs")
P("")

# ---------------- L3 structured (Open Targets)
if (RESULTS / "L3_refs.tsv").exists():
    l3 = R("L3_refs.tsv")
    l3p = R("L3_pairs.tsv")
    P("## L3 — structured check against Open Targets (target's correct ID; drug/clinical sources excluded)\n")
    P("For each citation of a gene–phenotype database, does that database (as integrated in Open Targets) hold a "
      "record for the target gene whose disease matches the asked indication (Minikel similarity ≥ 0.8)?\n")
    tab = pd.crosstab(l3.source, l3.L3_label, margins=True)
    P(md(tab.loc[tab.sort_values("All", ascending=False).index]))
    rep = l3[l3.id_repaired == "1"]
    P(f"\n- citations whose URL had another gene's ID, checked here against the right gene (repaired): {len(rep):,}; "
      f"of these, database supports the indication: {pct(int((rep.L3_label == 'db_supports_indication').sum()), len(rep))}")
    P("- Whether a claim is positive or negative ('no GWAS association') is not used: a regex flagged 87% as "
      "negative, which is not credible. Polarity is left to the L3 LLM step.\n")

    # backed HGC claims: L4 match, or L3 db match with positive wording
    l3pos = l3[l3.L3_label == "db_supports_indication"]   # polarity needs the LLM step; regex was too broad
    hgc_ok = set(l4[(l4.section == "HGC") & (l4.relevance == "matches_indication")].claim_id) | \
        set(l3pos[l3pos.section == "HGC"].claim_id)
    l3_seen = set(l3[l3.section == "HGC"].claim_id)
    hg = l4[l4.section == "HGC"].assign(backed=lambda d: d.claim_id.isin(hgc_ok),
                                         checked=lambda d: d.claim_id.isin(l3_seen) | d.relevance.isin(
                                             ["matches_indication", "related_disease_below_cutoff"]))
    agg = hg.groupby(["pair", "run"]).agg(backed=("backed", "any"), checked=("checked", "any"))
    o5 = out.set_index(["pair", "run"])[["supported"]].join(agg)
    o5["hgc_status"] = o5.apply(lambda r: "backed" if r.backed is True else
                                ("checked_not_backed" if r.checked is True else "not_checkable"), axis=1)
    P("### Human-genetics backing per output, after L3\n")
    P("- backed: ≥1 HGC claim with a cited record or cited database entry that matches the indication")
    P("- checked_not_backed: HGC citations could be checked, none matches the indication")
    P("- not_checkable: no HGC citation could be checked\n")
    P(md(pd.crosstab(o5.hgc_status, o5.supported.map({True: "supported", False: "not supported"}), margins=True)))
    P("")
    P("### Reference point: does Open Targets hold ANY human-genetic record matching the pair? (per pair)\n")
    P("This ignores the model's citations entirely, so it's a database lookup, not a check of the output.\n")
    gm = l3p.set_index("pair").genetic_match.map({"1": True, "0": False})
    for run in ["stream", "batch"]:
        s_ = out[out.run == run].set_index("pair").supported
        ct = pd.crosstab(s_.map({True: "ICES supported", False: "ICES not supported"}),
                         gm.reindex(s_.index).map({True: "OT genetic match", False: "no OT match"}), margins=True)
        P(f"**{run}**\n")
        P(md(ct))
        P("")
    fl2 = o5.reset_index()
    fl2 = fl2[fl2.pair.isin(flips)]
    P("### Flip pairs after L3\n")
    P(md(pd.crosstab(fl2.hgc_status, fl2.supported.map({True: "run that said supported",
                                                         False: "run that said not supported"}))))
    P(f"\n- flip pairs with an Open Targets genetic match: "
      f"{pct(int(gm.reindex(sorted(flips)).fillna(False).sum()), len(flips))}")
    P("")

(RESULTS / "SUMMARY.md").write_text("\n".join(lines))
print("\n".join(lines))
