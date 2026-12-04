"""Item #7, step 1 (free, offline): independent database check of every 13k T-I pair, split by evidence source.

For each of the 13,022 manuscript pairs: does the Open Targets Platform (current release, fetched and cached by
item #3, revision/item-03/cache/http_cache.sqlite) hold a record for the target gene at a disease matching the
asked indication? The match rule is Minikel's: MeSH similarity >= 0.8, or a MeSH descendant of the asked term.
Disease ID -> MeSH mapping, similarity, and the cached Open Targets rows are reused from item #3
(code/05_l3_structured.py), so the numbers agree with item #3's L3_pairs.tsv for the pooled source groups.

This check does not use GPT-5 output. It asks whether a newer, broader curated resource sees genetic evidence that
Minikel et al.'s 2023 data freeze did not. Drug/clinical sources (ChEMBL, clinical precedence, cancer biomarkers)
are excluded.

Source groups (Open Targets datasource ids):
  mendelian   clingen, gene2phenotype, genomics_england, orphanet, eva (ClinVar germline), uniprot_literature,
              uniprot_variants
  gwas        gwas_credible_sets   (GWAS Catalog / FinnGen / UKB credible sets, current release)
  burden      gene_burden          (rare-variant burden: Genebass, AZ PheWAS, etc.)
  somatic     intogen, cancer_gene_census, eva_somatic
  animal      impc                 (mouse; NOT human genetics)

Run from the repo root:
  revision/item-03/.venv/bin/python revision/item-07/code/01_ot_by_source.py   (needs requests)
Writes revision/item-07/results/ot_by_source.tsv (one row per pair, best similarity per group).
With ITEM03_COHORT=postcutoff it reads item-03 results_postcutoff/ and writes ot_by_source_postcutoff.tsv.
"""
import csv
import importlib.util
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[3]
I3 = ROOT / "revision" / "item-03" / "code"
OUT = ROOT / "revision" / "item-07" / "results"
sys.path.insert(0, str(I3))
spec = importlib.util.spec_from_file_location("l3s", I3 / "05_l3_structured.py")
l3s = importlib.util.module_from_spec(spec)
spec.loader.exec_module(l3s)
from common import COHORT, RESULTS, GeneIndex, load_similarity, load_mesh  # noqa: E402
OUT_NAME = "ot_by_source.tsv" if COHORT == "benchmark" else f"ot_by_source_{COHORT}.tsv"

GROUPS = {
    "mendelian": l3s.MENDELIAN,
    "gwas": {"gwas_credible_sets"},
    "burden": {"gene_burden"},
    "somatic": {"intogen", "cancer_gene_census", "eva_somatic"},
    "animal": {"impc"},
}
# single datasources too (to separate resources Minikel et al. used from those they did not)
for _s in sorted(l3s.MENDELIAN | {"intogen", "cancer_gene_census", "eva_somatic"}):
    GROUPS[_s] = {_s}


def main():
    OUT.mkdir(parents=True, exist_ok=True)
    genes = GeneIndex()
    terms = l3s.load_ontologies()
    import gzip
    from collections import defaultdict
    mesh_by_name = defaultdict(set)
    with gzip.open(l3s.MINIKEL / "mesh_all_vocab.tsv.gz", "rt") as f:
        next(f)
        for line in f:
            k, v = line.rstrip("\n").split("\t", 1)
            mesh_by_name[v.lower()].add(k)
    scr2best = {}
    with gzip.open(l3s.MINIKEL / "mesh_scr_to_best.tsv.gz", "rt") as f:
        next(f)
        for line in f:
            p = line.rstrip("\n").split("\t")
            if len(p) >= 2:
                scr2best[p[0]] = p[1]

    memo = {}

    def term_mesh(tid):  # identical to item-03 05_l3_structured.main.term_mesh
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

    outputs = [o for o in csv.DictReader(open(RESULTS / "outputs.tsv"), delimiter="\t") if o["run"] == "stream"]
    mesh_of = {o["pair"]: o["mesh"] for o in outputs}
    target_of = {o["pair"]: o["target"] for o in outputs}
    sim = load_similarity(set(mesh_of.values()))
    trees = load_mesh()[1]

    def msim(a, m):
        if a == m or any(tm.startswith(ta + ".") for ta in trees.get(a, []) for tm in trees.get(m, [])):
            return 1.0
        return sim.get((a, m))

    # cached Open Targets rows only (item #3 fetched them): never hit the network
    def cached_only(source, key, url, params=None, data=None, retries=4):
        hit = l3s.http.get_cached(source, key)
        if hit is None or hit[0] is None:
            raise RuntimeError(f"not in item-03 cache: {source} {key}")
        return hit[0], hit[1]
    l3s.http.fetch = cached_only
    n_miss = [0]
    by_target = {}
    for t in sorted(set(target_of.values())):
        ensg = genes.rec.get(t, {}).get("ensembl_gene_id", "")
        rows = l3s.ot_target(ensg) if ensg else None
        if rows is None:
            n_miss[0] += 1
        d = defaultdict(list)
        for r in rows or []:
            ms, _ = term_mesh(r["disease"]["id"])
            for ds in r["datasourceScores"]:
                if ds["id"] in l3s.EXCLUDED or ds["score"] <= 0:
                    continue
                d[ds["id"]].append((r["disease"]["id"], r["disease"]["name"], ms))
        by_target[t] = (rows is not None, d)

    def best(t, a, srcs):
        b, nm = None, ""
        for s in srcs:
            for did, name, ms in by_target[t][1].get(s, []):
                for m in ms:
                    v = msim(a, m)
                    if v is not None and (b is None or v > b):
                        b, nm = v, f"{did} {name}"
        return b, nm

    with open(OUT / OUT_NAME, "w", newline="") as fh:
        w = csv.writer(fh, delimiter="\t")
        w.writerow(["uid", "ot_checked"] + [f"ot_{g}_sim" for g in GROUPS] + [f"ot_{g}_disease" for g in GROUPS])
        for pair in sorted(mesh_of):
            t, a = target_of[pair], mesh_of[pair]
            res = [best(t, a, GROUPS[g]) for g in GROUPS]
            w.writerow([pair, int(by_target[t][0])] + [f"{s:.3f}" if s is not None else "" for s, _ in res]
                       + [n for _, n in res])
    print(f"pairs: {len(mesh_of):,}; targets without Open Targets data: {n_miss[0]}", file=sys.stderr)


if __name__ == "__main__":
    main()
