"""Step 14: cleaned output (gap #2). Free, offline: reads only results/*.tsv and reference/.

Every citation in every output gets one action. The ICES scores are not touched.
  keep    the record exists, and either refers to the target gene ('gene') or is a real record where gene identity
          does not apply / the paper exists but does not name the gene ('exists')
  repair  a gene page whose numeric ID points to another gene. The ID is rebuilt from the target's HGNC record
          (Ensembl, HGNC, UniProt, MGI, NCBI Gene). Ground: L2 showed numeric IDs are where the model slips, while the
          gene name is reliable (wrong-gene rate 0.9% for symbol URLs vs 7-94% for numeric IDs)
  flag    kept in the output but marked unverified: search/home pages, records we could not check, moved OMIM
          entries, free text, and papers that are probably unrelated (resolve, but name neither the gene nor a
          related disease; ~70% precise on a hand check, so this is not grounds for removal)
          Also flagged: a Reactome pathway that does not contain the gene, and EFO trait IDs that OLS cannot resolve
          (OLS 404s renamed/obsoleted terms too, so that is not proof of non-existence).
  remove  dropped from the evidence, only when provably wrong: the identifier does not exist (DOI: Crossref + doi.org
          registry; PMID: PubMed; Reactome: not in the release, spot-checked against the live ContentService; OMIM:
          API 404), the paper is retracted, or a wrong-gene record that cannot be repaired (a page naming another
          gene, or an OMIM entry for another gene's disorder)

Strict verification of a verdict (A_strict): >=1 HGC claim backed by a record that is BOTH about the target gene AND
about the asked indication (Minikel MeSH similarity >= 0.8), using only kept/repaired citations:
  (a) L3 structured: the cited database holds a record for the target gene at the indication (Open Targets)
  (b) a paper that exists, names the gene, and is indexed to a matching disease
  (c) an OMIM record for the target gene whose phenotype matches
  (d) streaming only: the L3-LLM check found an 'evidence for' HGC claim supported / partially supported AND judged
      the claim to be about the asked condition
The current tier A (11_l5.py) is looser: it also counts a disease-matched paper or trait page that does not name the
gene, and any L3-LLM support.

Writes results/clean/: refs_clean.tsv, claims_clean.tsv, outputs_clean.tsv, supported_clean.jsonl (the cleaned
evidence for every supported verdict, as a user would see it), CLEAN.md
"""
import json
import re
import sys
from collections import Counter

import pandas as pd

from common import RESULTS, GeneIndex, load_similarity

GENERIC = "no disease-specific content retrieved"


def generic_only_claims():
    """Claim ids whose sources, as shown to the L3-LLM check, are all generic gene pages with nothing retrieved."""
    out = set()
    for f in (RESULTS / "L3_full" / "requests").glob("*.json"):
        t = json.loads(f.read_text())["input"][1]["content"]
        body = t.split("retrieved sources):\n\n", 1)[1].rsplit("\n\nReturn one entry per claim", 1)[0]
        for b in re.split(r"\n\n(?=\[[A-Z_]+\|\d+\] )", body):
            m = re.match(r"\[([A-Z_]+)\|(\d+)\] ", b)
            if m and all(GENERIC in ln for ln in b.split("\n") if ln.startswith("  - ")):
                out.add(f"{f.stem}|stream|{m[1]}|{m[2]}")
    return out

R = lambda p: pd.read_csv(p, sep="\t", dtype=str, keep_default_na=False)
OUT = RESULTS / "clean"
SIM_CUTOFF = 0.8
SUP = {"Strong", "Very Strong"}

ID_FIELD = {  # ident prefix -> (HGNC column, how to render the ident, identifiers.org fallback prefix)
    "ENSG": ("ensembl_gene_id", lambda v: v, "ensembl:"),
    "HGNC:": ("hgnc_id", lambda v: v, "hgnc:"),
    "UniProt:": ("uniprot_ids", lambda v: "UniProt:" + v, "uniprot:"),
    "MGI:": ("mgd_id", lambda v: v, "mgi:"),
    "NCBIGene:": ("entrez_id", lambda v: "NCBIGene:" + v, "ncbigene:"),
}


def core(ident):
    """Part of the ident that appears in the URL."""
    for p in ("UniProt:", "NCBIGene:"):
        if ident.startswith(p):
            return ident[len(p):]
    return ident.split(".")[0]


def repair(ident, raw, target, genes):
    rec = genes.rec.get(target)
    if not rec:
        return None
    for pref, (col, render, fallback) in ID_FIELD.items():
        if ident.startswith(pref):
            val = rec.get(col, "").split("|")[0].strip()
            if not val:
                return None
            new = render(val)
            old_c, new_c = core(ident), core(new)
            url = raw.replace(old_c, new_c) if old_c in raw else ""
            m = re.search(r"/(ENSG\d+)-([A-Za-z0-9.-]+)", url)        # HPA: ENSG...-SYMBOL
            if m:
                url = url.replace(f"{m.group(1)}-{m.group(2)}", f"{m.group(1)}-{target}")
            return new, url or f"https://identifiers.org/{fallback}{new_c.replace('HGNC:', '').replace('MGI:', 'MGI:')}"
    return None


def classify(r, target, genes):
    """-> (action, reason, clean_ident, clean_url)"""
    st, rel, kind = r.status, r.gene_relation, r.kind
    if st == "not_found":
        if kind == "trait_page":   # OLS 404 also hits renamed/obsoleted EFO terms -> not proof of non-existence
            return "flag", "trait_id_not_resolved", r.ident, r.raw
        return "remove", "does_not_exist", "", ""
    if st == "retracted":
        return "remove", "retracted", "", ""
    if st == "not_a_record":
        return "flag", "not_a_record", r.ident, r.raw
    if st == "no_citation":
        return "flag", "free_text", "", ""
    if st == "moved":
        return "flag", "moved_record", r.ident, r.raw
    if st == "unchecked":
        return "flag", "unchecked", r.ident, r.raw
    # resolved
    if rel in ("other_gene", "related_gene"):
        if kind == "gene_page" and not r.ident.startswith("SYM:"):
            fix = repair(r.ident, r.raw, target, genes)
            if fix:
                return "repair", "wrong_id_repaired", fix[0], fix[1]
        why = "names_another_gene" if r.ident.startswith("SYM:") else (
            "omim_entry_of_another_gene" if kind == "omim" else "wrong_gene_not_repairable")
        return "remove", why, "", ""
    if rel == "gene_not_in_pathway":   # the pathway exists; the claim may cite it as context -> flag, not remove
        return "flag", "pathway_without_gene", r.ident, r.raw
    if rel in ("this_gene", "gene_mentioned", "gene_in_pathway"):
        return "keep", "gene", r.ident, r.raw
    if kind in ("pmid", "doi") and r.topic == "off_topic":
        return "flag", "probably_unrelated_paper", r.ident, r.raw
    return "keep", "exists", r.ident, r.raw


def main():
    OUT.mkdir(exist_ok=True)
    genes = GeneIndex()
    out = R(RESULTS / "outputs.tsv")
    claims = R(RESULTS / "claims.tsv")
    l2 = R(RESULTS / "L2_refs.tsv")
    refs = R(RESULTS / "refs.tsv")
    assert len(l2) == len(refs) and (l2.claim_id == refs.claim_id).all() and (l2.ident == refs.ident).all()
    l2["raw"] = refs.raw
    target_of = dict(zip(out.pair, out.target))
    mesh_of = dict(zip(out.pair, out.mesh))

    # ---------------------------------------------------------------- per reference
    acts = [classify(r, target_of[r.pair], genes) for r in l2.itertuples()]
    l2["action"], l2["reason"], l2["clean_ident"], l2["clean_url"] = zip(*acts)
    sim = load_similarity(set(out.mesh))

    def best_sim(row):
        if row.best_disease_sim:
            return float(row.best_disease_sim)
        s = [sim.get((mesh_of[row.pair], p)) for p in row.pheno_mesh.split(",") if p]
        s = [x for x in s if x is not None]
        return max(s) if s else None

    gene_ind = (l2.action.isin(["keep"]) & l2.reason.eq("gene") & l2.kind.isin(["pmid", "doi", "omim"]))
    l2["gene_and_indication"] = False
    idx = l2.index[gene_ind]
    l2.loc[idx, "gene_and_indication"] = [((s := best_sim(r)) is not None and s >= SIM_CUTOFF)
                                          for r in l2.loc[idx].itertuples()]
    l2[["claim_id", "pair", "run", "section", "source", "kind", "ident", "raw", "status", "gene_relation", "topic",
        "action", "reason", "clean_ident", "clean_url", "gene_and_indication"]].to_csv(
        OUT / "refs_clean.tsv", sep="\t", index=False)

    # ---------------------------------------------------------------- per claim
    l3 = R(RESULTS / "L3_refs.tsv")
    l3_ok = set(l3[l3.L3_label == "db_supports_indication"].claim_id)
    k = R(RESULTS / "L3_full" / "claims.tsv")
    llm_ok = set(k[(k.section == "HGC") & (k.polarity == "asserts_evidence_for") &
                   k.support.isin(["supported", "partially_supported"]) & (k.about_asked_condition == "yes")].claim_id)
    g = l2.groupby("claim_id")
    cs = pd.DataFrame({
        "n_refs": g.size(),
        "n_keep_gene": g.apply(lambda d: int(((d.action == "keep") & (d.reason == "gene")).sum())),
        "n_keep_exists": g.apply(lambda d: int(((d.action == "keep") & (d.reason == "exists")).sum())),
        "n_repair": g.apply(lambda d: int((d.action == "repair").sum())),
        "n_flag": g.apply(lambda d: int((d.action == "flag").sum())),
        "n_remove": g.apply(lambda d: int((d.action == "remove").sum())),
        "paper_gene_indication": g.gene_and_indication.any(),
    })
    cl = claims.merge(cs, left_on="claim_id", right_index=True, how="left")
    for c in ["n_refs", "n_keep_gene", "n_keep_exists", "n_repair", "n_flag", "n_remove"]:
        cl[c] = cl[c].fillna(0).astype(int)
    cl["paper_gene_indication"] = cl.paper_gene_indication.astype("boolean").fillna(False).astype(bool)
    cl["evidence_after_clean"] = "no_citation"
    cl.loc[cl.n_refs > 0, "evidence_after_clean"] = "nothing_left"
    cl.loc[cl.n_flag > 0, "evidence_after_clean"] = "unverified_only"
    cl.loc[cl.n_keep_exists > 0, "evidence_after_clean"] = "record_exists"
    cl.loc[(cl.n_keep_gene + cl.n_repair) > 0, "evidence_after_clean"] = "gene_record"
    cl["strict_backed"] = (cl.section == "HGC") & (
        cl.claim_id.isin(l3_ok) | cl.paper_gene_indication | (cl.claim_id.isin(llm_ok) & (cl.run == "stream")))
    # L3-LLM label after the GPT-5 audit (18_audit.py, 2026-11-29): when every source of a claim is a generic gene page
    # with nothing retrieved, gpt-5-mini's support labels were not reproducible (3-class agreement 12% for 'supported'),
    # so such 'supported' / 'partially_supported' labels are shown as cannot_assess. Does not touch A_strict (no route-(d) HGC claim is generic-only).
    gen = generic_only_claims()
    # the LLM sometimes echoed ids as "PAIR|stream|[HGC|2]": normalise so these labels are not lost
    sup = (k.assign(claim_id=k.claim_id.str.replace("[", "", regex=False).str.replace("]", "", regex=False))
           .drop_duplicates("claim_id").set_index("claim_id").support)
    cl["support_llm"] = cl.claim_id.map(sup).fillna("")
    demote = cl.claim_id.isin(gen) & cl.support_llm.isin(["supported", "partially_supported"])
    cl["support_clean"] = cl.support_llm.where(~demote, "cannot_assess")   # 'not_supported' kept: auditor agreed 92%
    cl.drop(columns=["summary", "citation"]).to_csv(OUT / "claims_clean.tsv", sep="\t", index=False)

    # ---------------------------------------------------------------- per output
    l5 = R(RESULTS / "L5_v1.tsv")[["pair", "run", "orig_ICES", "orig_verdict", "adj_verdict", "tier", "hgc_status", "E1"]]
    go = l2.groupby(["pair", "run"])
    oc = pd.DataFrame({
        "refs": go.size(),
        "refs_removed": go.apply(lambda d: int((d.action == "remove").sum())),
        "refs_repaired": go.apply(lambda d: int((d.action == "repair").sum())),
        "refs_flagged": go.apply(lambda d: int((d.action == "flag").sum())),
    }).reset_index()
    sb = cl[cl.section == "HGC"].groupby(["pair", "run"]).strict_backed.any().rename("A_strict").reset_index()
    o = l5.merge(oc, on=["pair", "run"], how="left").merge(sb, on=["pair", "run"], how="left")
    o["A_strict"] = o.A_strict.astype("boolean").fillna(False).astype(bool)
    nl = cl[(cl.section == "HGC") & (cl.claim_id.isin(l3_ok) | cl.paper_gene_indication)]
    nl_keys = set(zip(nl.pair, nl.run))
    o["A_strict_nollm"] = [(a, b) in nl_keys for a, b in zip(o.pair, o.run)]   # same route in both runs
    o["tier_strict"] = o.A_strict.map({True: "A_strict"}).fillna(o.tier.where(o.tier != "A_verified", "A_loose_only"))
    o.to_csv(OUT / "outputs_clean.tsv", sep="\t", index=False)

    # ---------------------------------------------------------------- cleaned evidence for supported verdicts
    sup_keys = set(zip(o[o.adj_verdict.isin(SUP)].pair, o[o.adj_verdict.isin(SUP)].run))
    refs_by_claim = {cid: d for cid, d in l2[[(p, r) in sup_keys for p, r in zip(l2.pair, l2.run)]].groupby("claim_id")}
    tier_of = {(a.pair, a.run): (a.tier, a.tier_strict, a.orig_ICES, a.adj_verdict) for a in o.itertuples()}
    with open(OUT / "supported_clean.jsonl", "w") as f:
        for (p, r), d in cl[[(a, b) in sup_keys for a, b in zip(cl.pair, cl.run)]].groupby(["pair", "run"]):
            t = tier_of[(p, r)]
            rec = {"pair": p, "run": r, "ICES": float(t[2]), "verdict": t[3], "tier": t[0], "tier_strict": t[1],
                   "evidence": []}
            for c in d.itertuples():
                rr = refs_by_claim.get(c.claim_id)
                cites = [] if rr is None else [
                    {"action": x.action, "reason": x.reason, "original": x.raw,
                     **({"cleaned": x.clean_url} if x.action == "repair" else {})} for x in rr.itertuples()]
                rec["evidence"].append({"section": c.section, "claim": c.summary,
                                        "evidence_after_clean": c.evidence_after_clean,
                                        "strict_backed": bool(c.strict_backed), "citations": cites})
            f.write(json.dumps(rec, ensure_ascii=False) + "\n")

    report(l2, cl, o)


def pct(a, b):
    return f"{a:,} / {b:,} ({100 * a / b:.1f}%)" if b else "0"


def report(l2, cl, o):
    L = ["# Cleaned output (gap #2): what happens to the citations", "",
         "Script `code/14_clean.py` (free, offline). ICES scores unchanged. One action per citation.", ""]
    sup_o = o[o.orig_verdict.isin(SUP)]
    sup_keys = set(zip(sup_o.pair, sup_o.run))
    in_sup = pd.Series([(p, r) in sup_keys for p, r in zip(l2.pair, l2.run)], index=l2.index)
    for name, d in [(f"all {l2.groupby(['pair', 'run']).ngroups:,} outputs", l2), ("supported verdicts only (ICES >= 4, all runs)", l2[in_sup])]:
        L += [f"## Citations, {name}", "", "| action | reason | n | % |", "|---|---|--:|--:|"]
        vc = d.groupby(["action", "reason"]).size().sort_values(ascending=False)
        for (a, rs), n in vc.items():
            L.append(f"| {a} | {rs} | {n:,} | {100 * n / len(d):.1f} |")
        L += [f"| **total** | | **{len(d):,}** | |", ""]
        a = d.action.value_counts()
        L += ["Summary: " + ", ".join(f"{x} {a.get(x, 0):,} ({100 * a.get(x, 0) / len(d):.1f}%)"
                                     for x in ["keep", "repair", "flag", "remove"]), ""]
    L += ["## Claims after cleaning", ""]
    for name, d in [("all claims", cl), ("HGC claims in supported verdicts",
                                         cl[(cl.section == "HGC") &
                                            pd.Series([(p, r) in sup_keys for p, r in zip(cl.pair, cl.run)],
                                                      index=cl.index)])]:
        vc = d.evidence_after_clean.value_counts()
        L += [f"**{name}** (n = {len(d):,})", "", "| evidence left | n | % |", "|---|--:|--:|"]
        for x in ["gene_record", "record_exists", "unverified_only", "nothing_left", "no_citation"]:
            L.append(f"| {x} | {vc.get(x, 0):,} | {100 * vc.get(x, 0) / len(d):.1f} |")
        L.append("")
    L += ["`gene_record` = at least one surviving citation is a record of the target gene (kept or repaired); "
          "`record_exists` = surviving citations exist but are not gene-specific (e.g. a paper that does not name the "
          "gene, a trait page); `unverified_only` = only flagged citations left; `nothing_left` = every citation "
          "was removed.", ""]
    L += ["## Do the supported verdicts still stand on verified evidence?", "",
          "| run | supported (adjudicated) | tier A (current, loose) | A_strict (gene AND indication) | "
          "A_strict without the L3-LLM route | any citation removed | any repaired |",
          "|---|--:|--:|--:|--:|--:|--:|"]
    for run in ["stream", "batch"]:
        d = o[(o.run == run) & o.adj_verdict.isin(SUP)]
        L.append(f"| {run} | {len(d):,} | {pct(int((d.tier == 'A_verified').sum()), len(d))} | "
                 f"{pct(int(d.A_strict.sum()), len(d))} | "
                 f"{pct(int(no_llm_strict(cl, d).sum()), len(d))} | "
                 f"{pct(int((d.refs_removed > 0).sum()), len(d))} | {pct(int((d.refs_repaired > 0).sum()), len(d))} |")
    L.append("")
    (OUT / "CLEAN.md").write_text("\n".join(L))
    print("\n".join(L), file=sys.stderr)


def no_llm_strict(cl, d):
    h = cl[(cl.section == "HGC")]
    l3 = R(RESULTS / "L3_refs.tsv")
    l3_ok = set(l3[l3.L3_label == "db_supports_indication"].claim_id)
    ok = h[h.claim_id.isin(l3_ok) | h.paper_gene_indication]
    keys = set(zip(ok.pair, ok.run))
    return pd.Series([(p, r) in keys for p, r in zip(d.pair, d.run)], index=d.index)


if __name__ == "__main__":
    main()
