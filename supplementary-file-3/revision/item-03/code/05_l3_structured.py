"""Step 5 — L3 structured check (free; no LLM): does the database a claim cites actually hold a
gene–disease record for the TARGET gene that matches the asked indication?

Source of truth: Open Targets Platform (GraphQL), which integrates the gene–phenotype databases the outputs
cite. The check uses the target's correct Ensembl ID from HGNC, so it works even when the cited URL had a
mistyped ID (those references are flagged id_repaired). Drug/clinical sources are never used.

Cited source -> Open Targets data sources checked:
"""
import csv
import gzip
import json
import re
import sys
from collections import defaultdict, deque

from common import load_mesh, MINIKEL, REF, RESULTS, GeneIndex, Http, load_similarity

csv.field_size_limit(10 ** 8)
SIM_CUTOFF = 0.8
MENDELIAN = {"clingen", "gene2phenotype", "genomics_england", "orphanet", "eva", "uniprot_literature",
             "uniprot_variants"}
GENETIC = MENDELIAN | {"gwas_credible_sets", "gene_burden"}
SOURCE_MAP = {
    "gwas": {"gwas_credible_sets"},
    "opentargets": GENETIC,
    "genebass": {"gene_burden"},
    "clingen": {"clingen"},
    "gencc": MENDELIAN,
    "monarch": MENDELIAN,
    "panelapp": {"genomics_england"},
    "gene2phenotype": {"gene2phenotype"},
    "intogen": {"intogen"},
    "cosmic": {"cancer_gene_census"},
    "impc": {"impc"},
    "mgi": {"impc"},
}
EXCLUDED = {"clinical_precedence", "chembl", "cancer_biomarkers"}     # drug / trial evidence: never used
__doc__ += "\n".join(f"  {k:15s} {sorted(v)}" for k, v in SOURCE_MAP.items())

NEG = re.compile(r"\b(no|not|lack(s|ing)?|absen(t|ce)|did not|does not|do not|none|without|fail(s|ed)? to|"
                 r"neither|nor|null)\b", re.I)

http = Http(min_interval={"opentargets": 0.15})
http.s.headers["Content-Type"] = "application/json"
OT_URL = "https://api.platform.opentargets.org/api/v4/graphql"
OT_Q = """query q($id:String!, $i:Int!) { target(ensemblId:$id) { approvedSymbol
  associatedDiseases(page:{index:$i,size:3000}) { count rows { disease { id name }
  datasourceScores { id score } } } } }"""


def ot_target(ensg):
    """All associated diseases for a target (all pages), cached per page."""
    rows, i = [], 0
    while True:
        st, body = http.fetch("opentargets", f"{ensg}#p{i}", OT_URL,
                              data=json.dumps({"query": OT_Q, "variables": {"id": ensg, "i": i}}))
        if st != 200:
            return None
        d = json.loads(body).get("data", {}).get("target")
        if not d:
            return []
        ad = d["associatedDiseases"]
        rows += ad["rows"]
        if len(rows) >= ad["count"] or not ad["rows"]:
            return rows
        i += 1


def load_ontologies():
    """term id (MONDO_0000001 style) -> name, synonyms, MeSH xrefs, parents."""
    terms = {}
    for fn in ["mondo.obo", "efo.obo", "hp.obo"]:
        cur = None
        with open(REF / fn, encoding="utf-8") as f:
            for line in f:
                line = line.rstrip("\n")
                if line == "[Term]":
                    cur = {"name": "", "syn": [], "mesh": set(), "parents": set()}
                    continue
                if line.startswith("[") and line != "[Term]":
                    cur = None
                    continue
                if cur is None or ": " not in line:
                    continue
                k, v = line.split(": ", 1)
                if k == "id":
                    tid = v.replace(":", "_", 1)
                    if tid in terms:          # same term in several files: merge into the first record
                        cur = terms[tid]
                    else:
                        terms[tid] = cur
                elif k == "name":
                    cur["name"] = cur["name"] or v
                elif k == "synonym":
                    m = re.match(r'"(.*)" (EXACT|RELATED|NARROW|BROAD)', v)
                    if m and m.group(2) == "EXACT":
                        cur["syn"].append(m.group(1))
                elif k == "xref":
                    m = re.match(r"(?:MESH|MSH):([CD]\d+)", v)
                    if m:
                        cur["mesh"].add(m.group(1))
                elif k == "is_a":
                    cur["parents"].add(v.split(" ")[0].replace(":", "_", 1))
    return terms


def main():
    genes = GeneIndex()
    terms = load_ontologies()
    print(f"ontology terms: {len(terms):,}", file=sys.stderr)

    # MeSH names + entry terms -> descriptor ids
    mesh_by_name = defaultdict(set)
    with gzip.open(MINIKEL / "mesh_all_vocab.tsv.gz", "rt") as f:
        next(f)
        for line in f:
            k, v = line.rstrip("\n").split("\t", 1)
            mesh_by_name[v.lower()].add(k)
    scr2best = {}
    with gzip.open(MINIKEL / "mesh_scr_to_best.tsv.gz", "rt") as f:
        next(f)
        for line in f:
            p = line.rstrip("\n").split("\t")
            if len(p) >= 2:
                scr2best[p[0]] = p[1]

    memo = {}

    def term_mesh(tid):
        """(mesh ids, how): direct xref > exact name/synonym > nearest ancestor with a xref (≤3 hops)."""
        if tid in memo:
            return memo[tid]
        t = terms.get(tid)
        res = (set(), "unmapped")
        if t:
            if t["mesh"]:
                res = ({scr2best.get(m, m) for m in t["mesh"]}, "xref")
            else:
                hit = set()
                for nm in [t["name"]] + t["syn"]:
                    hit |= mesh_by_name.get(nm.lower(), set())
                if hit:
                    res = ({scr2best.get(m, m) for m in hit}, "name")
                else:
                    # level by level; ALL xref'd ancestors at the nearest level (deterministic, order-free)
                    level, seen = set(t["parents"]), set()
                    for d in (1, 2, 3):
                        level -= seen
                        seen |= level
                        got = {scr2best.get(m, m) for p in level for m in (terms.get(p) or {}).get("mesh", [])}
                        if got:
                            res = (got, f"ancestor{d}")
                            break
                        level = {pp for p in level for pp in (terms.get(p) or {}).get("parents", [])}
        memo[tid] = res
        return res

    outputs = list(csv.DictReader(open(RESULTS / "outputs.tsv"), delimiter="\t"))
    mesh_of = {o["pair"]: o["mesh"] for o in outputs}
    target_of = {o["pair"]: o["target"] for o in outputs}
    sim = load_similarity(set(mesh_of.values()))

    trees = load_mesh()[1]

    def narrower(a, m):
        """m sits below the asked term a in the MeSH tree (a subtype of the asked indication counts as a match)"""
        return any(tm.startswith(ta + ".") for ta in trees.get(a, []) for tm in trees.get(m, []))

    def msim(a, m):
        return 1.0 if a == m or narrower(a, m) else sim.get((a, m))

    # ---- fetch Open Targets for every target (free; cached)
    targets = sorted(set(target_of.values()))
    ot = {}
    for n, t in enumerate(targets):
        ensg = genes.rec.get(t, {}).get("ensembl_gene_id", "")
        if not ensg:
            ot[t] = None
            continue
        ot[t] = ot_target(ensg)
        if n % 100 == 0:
            print(f"  open targets {n + 1}/{len(targets)}", file=sys.stderr)

    # per target: datasource -> list of (disease id, name, mesh set, how)
    by_target = {}
    for t, rows in ot.items():
        d = defaultdict(list)
        for r in rows or []:
            ms, how = term_mesh(r["disease"]["id"])
            for ds in r["datasourceScores"]:
                if ds["id"] in EXCLUDED or ds["score"] <= 0:
                    continue
                d[ds["id"]].append((r["disease"]["id"], r["disease"]["name"], ms, how))
        by_target[t] = d

    def best_match(t, asked, sources):
        best = (None, "", "")
        n = 0
        for s in sources:
            for did, nm, ms, how in by_target.get(t, {}).get(s, []):
                n += 1
                for m in ms:
                    v = msim(asked, m)
                    if v is not None and (best[0] is None or v > best[0]):
                        best = (v, f"{did} {nm}", how + ("+narrower" if v == 1.0 and m != asked else ""))
        return n, best

    # ---- per reference
    l2 = list(csv.DictReader(open(RESULTS / "L2_refs.tsv"), delimiter="\t"))
    claims = {c["claim_id"]: c["summary"] for c in csv.DictReader(open(RESULTS / "claims.tsv"), delimiter="\t")}
    w = csv.writer(open(RESULTS / "L3_refs.tsv", "w", newline=""), delimiter="\t")
    w.writerow(["claim_id", "pair", "run", "section", "source", "ident", "id_repaired", "ot_sources", "n_db_records",
                "best_sim", "best_disease", "mesh_via", "claim_polarity", "L3_label"])
    for r in l2:
        if r["kind"] != "gene_page" or r["source"] not in SOURCE_MAP:
            continue
        pair, t = r["pair"], target_of[r["pair"]]
        srcs = SOURCE_MAP[r["source"]]
        if ot.get(t) is None:
            label, n, best = "unchecked", 0, (None, "", "")
        else:
            n, best = best_match(t, mesh_of[pair], srcs)
            if n == 0:
                label = "db_has_no_record_for_gene"
            elif best[0] is None:
                label = "db_records_unmappable"
            elif best[0] >= SIM_CUTOFF:
                label = "db_supports_indication"
            else:
                label = "db_related_disease_only"
        pol = "negative" if NEG.search(claims.get(r["claim_id"], "")) else "positive"
        w.writerow([r["claim_id"], pair, r["run"], r["section"], r["source"], r["ident"],
                    int(r["gene_relation"] in ("other_gene", "related_gene")), "|".join(sorted(srcs)), n,
                    f"{best[0]:.3f}" if best[0] is not None else "", best[1], best[2], pol, label])

    # ---- per pair: does ANY Open Targets genetic source match? (reference point for L5)
    w2 = csv.writer(open(RESULTS / "L3_pairs.tsv", "w", newline=""), delimiter="\t")
    w2.writerow(["pair", "target", "mesh", "genetic_best_sim", "genetic_best_disease", "genetic_match",
                 "animal_best_sim", "somatic_best_sim"])
    for pair in sorted(mesh_of):
        t, a = target_of[pair], mesh_of[pair]
        _, g = best_match(t, a, GENETIC)
        _, an = best_match(t, a, {"impc"})
        _, so = best_match(t, a, {"intogen", "cancer_gene_census", "eva_somatic"})
        f = lambda x: f"{x[0]:.3f}" if x[0] is not None else ""
        w2.writerow([pair, t, a, f(g), g[1], int((g[0] or 0) >= SIM_CUTOFF), f(an), f(so)])
    print("L3 structured written", file=sys.stderr)


if __name__ == "__main__":
    main()
