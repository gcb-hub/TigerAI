"""Step 3 — apply the no-LLM layers to every output, using only cached lookups and local files.

  L0  internal consistency            -> results/L0_outputs.tsv
  L1  pair check (deterministic part) -> results/L1_outputs.tsv
  L2  citation check, per reference   -> results/L2_refs.tsv
  L4  relevance, per claim            -> results/L4_claims.tsv
No network access: run 02_resolve.py first. Unresolved lookups are labelled 'unchecked', never 'wrong'.
"""
import csv
import gzip
import json
import re
import sqlite3
import sys
from collections import defaultdict

from common import CACHE_DB, MINIKEL, REF, RESULTS, SECTIONS, GeneIndex, load_mesh, load_similarity, mentions_gene

csv.field_size_limit(10 ** 8)
importlib_extract = __import__("01_extract")
split_citation = importlib_extract.split_citation

BANDS = [(5.0, "Very Strong"), (4.0, "Strong"), (3.0, "Moderate"), (2.0, "Weak"), (0.0, "Insufficient")]
SIM_CUTOFF = 0.8

# gene-level resources that say nothing about a phenotype
GENE_ONLY_SOURCES = {"gtex", "hpa", "reactome", "uniprot", "string", "biogrid", "go", "gnomad", "ensembl", "depmap",
                     "expression_atlas", "ncbi_gene"}
# gene pages that list gene-phenotype links, but the URL does not say which phenotype (needs L3)
GENE_PHENO_PAGES = {"gwas", "opentargets", "genebass", "clingen", "gencc", "monarch", "intogen", "cosmic", "panelapp",
                    "gene2phenotype", "impc", "mgi"}

REINTERP = re.compile(
    r"(we |here |this (analysis|assessment) )?(interpret|interpreted|treat(ed)? .{0,40} as|assum(e|ing|ed) .{0,40}"
    r"(refers?|means?|intended)|taken (here )?(to mean|as)|construed|in the sense of|as a proxy for|if .{0,40} is intended|"
    r"refers? (here )?to|ambiguous)", re.I)


def band(x):
    for lo, name in BANDS:
        if x >= lo:
            return name
    return "Insufficient"


def cache_loader():
    db = sqlite3.connect(CACHE_DB)

    def get(source, key):
        r = db.execute("SELECT status, body FROM cache WHERE source=? AND key=?", (source, key)).fetchone()
        if not r:
            return None, None
        return r[0], (json.loads(r[1]) if r[0] == 200 and r[1] else None)
    return get


def norm_doi(d):
    d = d.strip().lower()
    d = re.sub(r"^(https?://(dx\.)?doi\.org/|doi:)", "", d)
    d = re.sub(r"(/full|/abstract|/pdf|/epdf|\.pdf|/fulltext)$", "", d)
    return d.rstrip(".);,")


def main():
    genes = GeneIndex()
    names, trees = load_mesh()
    get = cache_loader()

    # MGI marker -> mouse symbol -> human symbols
    mgi_sym = {}
    with open(REF / "MRK_List2.rpt") as f:
        next(f)
        for line in f:
            p = line.rstrip("\n").split("\t")
            mgi_sym[p[0]] = p[6]
    hom = defaultdict(lambda: {"mouse": set(), "human": set()})
    with open(REF / "HOM_MouseHumanSequence.rpt") as f:
        next(f)
        for line in f:
            p = line.rstrip("\n").split("\t")
            if "mouse" in p[1]:
                hom[p[0]]["mouse"].add(p[5])
            elif "human" in p[1]:
                hom[p[0]]["human"].add(p[3])
    mgi2human = defaultdict(set)
    for c in hom.values():
        for m in c["mouse"]:
            mgi2human[m] |= c["human"]

    # Reactome: pathway -> set(UniProt)
    reactome = defaultdict(set)
    with open(REF / "reactome_human_uniprot2pathway.tsv") as f:
        for line in f:
            u, pw, _ = line.rstrip("\n").split("\t")
            reactome[pw].add(u)

    # Minikel OMIM phenotype MIM -> MeSH, and MeSH SCR -> descriptor
    mim2mesh = defaultdict(set)
    with gzip.open(MINIKEL / "assoc.tsv.gz", "rt") as f:
        hdr = next(f).rstrip("\n").split("\t")
        i_src, i_tr, i_mesh = hdr.index("source"), hdr.index("original_trait"), hdr.index("mesh_id")
        for line in f:
            p = line.rstrip("\n").split("\t")
            if p[i_src] == "OMIM":
                for m in re.findall(r"\b(\d{6})\b", p[i_tr]):
                    mim2mesh[m].add(p[i_mesh])
    scr2best = {}
    with gzip.open(MINIKEL / "mesh_scr_to_best.tsv.gz", "rt") as f:
        next(f)
        for line in f:
            p = line.rstrip("\n").split("\t")
            if len(p) >= 2:
                scr2best[p[0]] = p[1]

    outputs = list(csv.DictReader(open(RESULTS / "outputs.tsv"), delimiter="\t"))
    asked = {o["mesh"] for o in outputs}
    print("loading similarity ...", file=sys.stderr)
    sim = load_similarity(asked)

    def mesh_sim(asked_id, m):
        m = scr2best.get(m, m)
        if m == asked_id:
            return 1.0
        return sim.get((asked_id, m))

    def is_disease_mesh(m):
        return any(t.startswith(("C", "F03")) for t in trees.get(m, []))

    # ------------------------------------------------------------------ L0 + L1 (per output)
    l0 = open(RESULTS / "L0_outputs.tsv", "w", newline="")
    l1 = open(RESULTS / "L1_outputs.tsv", "w", newline="")
    w0, w1 = csv.writer(l0, delimiter="\t"), csv.writer(l1, delimiter="\t")
    w0.writerow(["pair", "run", "parsed", "verdict_band_ok", "scores_in_range", "n_claims", "empty_sections",
                 "n_cited", "n_cited_in_register", "n_register_not_cited", "register_match_frac", "L0_flag"])
    w1.writerow(["pair", "run", "mesh", "indication_asked", "mesh_best_name", "tree_top", "is_sign_symptom_C23",
                 "indication_field_differs", "reinterpretation_text", "L1_flag"])

    refs_by_output = defaultdict(list)
    for r in csv.DictReader(open(RESULTS / "refs.tsv"), delimiter="\t"):
        refs_by_output[(r["pair"], r["run"])].append(r)
    claims_by_output = defaultdict(list)
    for c in csv.DictReader(open(RESULTS / "claims.tsv"), delimiter="\t"):
        claims_by_output[(c["pair"], c["run"])].append(c)

    for o in outputs:
        key = (o["pair"], o["run"])
        if o["parsed"] != "1":
            w0.writerow([o["pair"], o["run"], 0] + [""] * 8 + ["unparsed"])
            continue
        sc = [o[k] for k in ["HGC", "BIO_COH", "FUNC_ANIMAL", "CONSISTENCY", "ICES"]]
        try:
            scf = [float(x) for x in sc]
            in_range = all(0 <= x <= 6 for x in scf)
            band_ok = band(scf[4]) == o["verdict"]
        except ValueError:
            in_range, band_ok = False, False
        secs = {c["section"] for c in claims_by_output[key]}
        empty = [s for s in SECTIONS if s not in secs]
        cited = {(r["kind"], (r["ident"] or r["raw"]).lower()) for r in refs_by_output[key] if r["kind"] != "free_text"}
        reg = set()
        for rid in json.loads(o["register_ids"] or "[]"):
            for x in split_citation(rid):
                if x[2] != "free_text":
                    reg.add((x[2], (x[3] or x[0]).lower()))
        n_in = len(cited & reg)
        frac = n_in / len(cited) if cited else ""
        flag = []
        if not band_ok:
            flag.append("verdict_band")
        if not in_range:
            flag.append("score_range")
        if cited and frac < 0.5:
            flag.append("register_mismatch")
        w0.writerow([o["pair"], o["run"], 1, int(band_ok), int(in_range), o["n_claims"], ",".join(empty),
                     len(cited), n_in, len(reg - cited), f"{frac:.2f}" if frac != "" else "", ",".join(flag) or "ok"])

        m = o["mesh"]
        tops = sorted({t[:3] for t in trees.get(m, [])})
        c23 = any(t.startswith("C23") for t in trees.get(m, []))
        diff = o["indication_field"].strip().lower() != o["indication_asked"].strip().lower()
        txt = o["integration_summary"] + " || " + o["notes"]
        hit = REINTERP.search(txt)
        snippet = ""
        if hit:
            a, b = max(0, hit.start() - 80), min(len(txt), hit.end() + 120)
            snippet = txt[a:b]
        w1.writerow([o["pair"], o["run"], m, o["indication_asked"], names.get(m, ""), ",".join(tops), int(c23),
                     int(diff), snippet, "possible_reinterpretation" if hit else "no_signal"])
    l0.close()
    l1.close()

    # ------------------------------------------------------------------ L2 (per reference)
    target_of = {o["pair"]: o["target"] for o in outputs}
    mesh_of = {o["pair"]: o["mesh"] for o in outputs}

    def gene_relation(target, symbols):
        if not symbols:
            return "unmapped"
        if target in symbols:
            return "this_gene"
        tg = genes.gene_groups(target)
        if tg and any(tg & genes.gene_groups(s) for s in symbols):
            return "related_gene"
        return "other_gene"

    def symbols_for_gene_ident(ident, source):
        ident = ident.strip()
        if ident.startswith("SYM:"):
            return genes.symbols_for_symbol(ident[4:])
        if re.match(r"^ENSG\d+", ident):
            return genes.symbols_for_id(ident.split(".")[0])
        if ident.startswith(("HGNC:", "NCBIGene:", "UniProt:")):
            return genes.symbols_for_id(ident)
        if ident.startswith("MGI:"):
            s = genes.symbols_for_id(ident)
            if s:
                return s
            hs = mgi2human.get(ident, set())
            if hs:
                return {x for h in hs for x in genes.symbols_for_symbol(h)}
            ms = mgi_sym.get(ident)
            if not ms:
                return set()
            return genes.symbols_for_symbol(ms) or {"mouse:" + ms}   # mouse-only marker (e.g. pseudogene)
        if source in ("impc", "mgi"):
            return genes.symbols_for_symbol(ident)
        return genes.symbols_for_symbol(ident)

    l2 = open(RESULTS / "L2_refs.tsv", "w", newline="")
    w2 = csv.writer(l2, delimiter="\t")
    w2.writerow(["claim_id", "pair", "run", "section", "source", "kind", "ident", "status", "gene_relation",
                 "resolved_title", "pheno_mesh", "detail", "topic", "best_disease_sim"])
    ref_rows = []
    for key, refs in refs_by_output.items():
        for r in refs:
            pair, target = r["pair"], target_of.get(r["pair"], "")
            kind, ident, src = r["kind"], r["ident"], r["source"]
            status, rel, title, pheno, detail = "unchecked", "n/a", "", [], ""
            topic, bsim = "", ""
            if r["record"] in ("search_page", "home_page", "list_page"):
                status = "not_a_record"
            elif kind == "free_text":
                status = "no_citation"
            elif kind == "omim":
                st, rec = get("omim", ident)
                if st is None:
                    status = "unchecked"
                elif st != 200:
                    status = "not_found"
                else:
                    status = "moved" if rec["status"] in ("moved", "removed") else "resolved"
                    title = rec["title"]
                    syms = set(rec["gene_entry_symbols"]) | set(rec["phenotype_gene_symbols"])
                    rel = gene_relation(target, {x for s in syms for x in genes.symbols_for_symbol(s)} or syms)
                    mims = [ident] if rec["prefix"] != "*" else [str(g["pheno_mim"]) for g in rec["gene_phenotypes"]
                                                                  if g.get("pheno_mim")]
                    for mm in mims:
                        pheno += sorted(mim2mesh.get(mm, set()))
                    if not pheno:
                        for mo in rec["mondo"]:
                            s2, orec = get("ols", mo)
                            if orec:
                                pheno += orec["mesh"]
                    detail = f"prefix={rec['prefix']}"
            elif kind in ("pmid", "doi"):
                if kind == "pmid":
                    st, rec = get("pubmed", ident)
                else:
                    st, rec = get("doi", norm_doi(ident))
                    if rec and rec.get("pmid"):
                        s3, prec = get("pubmed", rec["pmid"])
                        if prec:
                            rec = {**rec, "mesh": prec["mesh"], "pub_types": prec["pub_types"],
                                   "abstract": rec["abstract"] or prec["abstract"]}
                if st is None:
                    status = "unchecked"
                elif st != 200:
                    status = "not_found"
                else:
                    status = "retracted" if rec.get("retracted") else "resolved"
                    title = rec.get("title", "")
                    rel = "gene_mentioned" if mentions_gene(title + " " + rec.get("abstract", ""),
                                                            genes.mention_terms(target)) else "gene_not_mentioned"
                    pheno = [m["ui"] for m in rec.get("mesh", []) if is_disease_mesh(m["ui"])]
                    pts = rec.get("pub_types", [])
                    detail = "pubtypes=" + "|".join(pts)
                    sims = [x for x in (mesh_sim(mesh_of[pair], p_) for p_ in pheno) if x is not None]
                    best_s = max(sims) if sims else None
                    bsim = f"{best_s:.3f}" if best_s is not None else ""
                    has_text = bool(rec.get("abstract")) or bool(rec.get("mesh"))
                    g_ok, d_ok = rel == "gene_mentioned", (best_s or 0) >= SIM_CUTOFF
                    topic = ("gene+disease" if g_ok and d_ok else "gene" if g_ok else "disease" if d_ok
                             else "no_text" if not has_text else
                             "off_topic" if (best_s is None or best_s < 0.3) else "neither_related_disease")
            elif kind == "gene_page":
                syms = symbols_for_gene_ident(ident, src)
                status = "resolved" if syms else "unchecked"
                rel = gene_relation(target, syms)
                title = ",".join(sorted(syms))
                m_sym = re.search(r"/ENSG\d+-([A-Za-z0-9.-]+)", r["raw"])
                if m_sym and syms and not (genes.symbols_for_symbol(m_sym.group(1)) & syms):
                    detail = "id_symbol_conflict:url_says=" + m_sym.group(1)
            elif kind == "pathway" and src == "reactome":
                members = reactome.get(ident)
                if members is None:
                    status = "not_found"
                else:
                    status = "resolved"
                    tu = {u for u in genes.rec.get(target, {}).get("uniprot_ids", "").split("|") if u}
                    rel = "gene_in_pathway" if tu & members else "gene_not_in_pathway"
            elif kind == "trait_page":
                st, rec = get("ols", ident)
                if st is None:
                    status = "unchecked"
                elif rec is None:
                    status = "not_found"
                else:
                    status = "resolved"
                    title = rec["label"]
                    pheno = list(rec["mesh"])
                    if not pheno:
                        for mo in rec["mondo"]:
                            s2, orec = get("ols", mo)
                            if orec:
                                pheno += orec["mesh"]
            row = [r["claim_id"], pair, r["run"], r["section"], src, kind, ident, status, rel, title[:200],
                   ",".join(sorted(set(pheno))), detail, topic, bsim]
            w2.writerow(row)
            ref_rows.append(row)
    l2.close()

    # ------------------------------------------------------------------ L4 (per claim)
    by_claim = defaultdict(list)
    for row in ref_rows:
        by_claim[row[0]].append(row)
    l4 = open(RESULTS / "L4_claims.tsv", "w", newline="")
    w4 = csv.writer(l4, delimiter="\t")
    w4.writerow(["claim_id", "pair", "run", "section", "n_refs", "n_wrong_gene_refs", "n_not_found", "n_not_record",
                 "best_sim", "best_sim_mesh", "relevance"])
    rank = {"only_wrong_gene_refs": 0, "matches_indication": 6, "related_disease_below_cutoff": 5, "phenotype_unmapped": 4,
            "gene_page_phenotype_unspecified": 3, "gene_only": 2, "no_checkable_ref": 1}
    for cid, rows in by_claim.items():
        pair = rows[0][1]
        asked_m = mesh_of[pair]
        usable = [x for x in rows if x[7] in ("resolved", "retracted") and x[8] not in ("other_gene", "related_gene")]
        best, best_m, labels = None, "", []
        for x in usable:
            src, kind = x[4], x[5]
            phen = [p for p in x[10].split(",") if p]
            if phen:
                sims = [(mesh_sim(asked_m, p), p) for p in phen]
                sims = [(s, p) for s, p in sims if s is not None]
                if sims:
                    s, p = max(sims)
                    if best is None or s > best:
                        best, best_m = s, p
                    labels.append("matches_indication" if s >= SIM_CUTOFF else "related_disease_below_cutoff")
                else:
                    labels.append("phenotype_unmapped")
            elif kind == "gene_page" and src in GENE_PHENO_PAGES:
                labels.append("gene_page_phenotype_unspecified")
            elif kind == "pathway" or src in GENE_ONLY_SOURCES:
                labels.append("gene_only")
            elif kind in ("pmid", "doi", "omim", "trait_page"):
                labels.append("phenotype_unmapped")
        if not labels and rows and all(x[8] in ("other_gene", "related_gene") or x[7] in ("not_a_record", "no_citation")
                                       for x in rows) and any(x[8] in ("other_gene", "related_gene") for x in rows):
            labels = ["only_wrong_gene_refs"]
        rel = max(labels, key=lambda z: rank[z]) if labels else "no_checkable_ref"
        w4.writerow([cid, pair, rows[0][2], rows[0][3], len(rows),
                     sum(x[8] in ("other_gene", "related_gene") for x in rows),
                     sum(x[7] == "not_found" for x in rows),
                     sum(x[7] in ("not_a_record", "no_citation") for x in rows),
                     f"{best:.3f}" if best is not None else "", best_m, rel])
    l4.close()
    print("layers written", file=sys.stderr)


if __name__ == "__main__":
    main()
