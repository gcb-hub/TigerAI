"""Step 2 — look up every distinct identifier in results/refs.tsv against FREE external sources.

All sources here are free (no billing). Responses are cached per identifier in cache/http_cache.sqlite.
  omim      OMIM API (key)          entry type, title, gene(s), MONDO ids         batches of 20
  pubmed    NCBI E-utilities (key)  exists, title, abstract, year, pub types, MeSH batches of 200
  doi       OpenAlex, then Crossref exists, title, abstract, year, retraction     batches of 50
  ols       EBI OLS4                EFO/MONDO term -> label, MeSH cross-references one per term
Usage: python 02_resolve.py [omim pubmed doi ols] [--pairs ...]
"""
import argparse
import hashlib
import csv
import json
import re
import sys
import xml.etree.ElementTree as ET

from common import Http, RESULTS, load_env

ENV = load_env()
http = Http(min_interval={"omim": 0.6, "pubmed": 0.12, "openalex": 0.12, "crossref": 0.25, "doi_handle": 0.1, "ols": 0.12})


def _h(batch):
    return hashlib.md5(",".join(batch).encode()).hexdigest()[:12]


def chunks(xs, n):
    for i in range(0, len(xs), n):
        yield xs[i:i + n]


def todo(source, ids):
    return [i for i in ids if http.get_cached(source, i) is None]


# --------------------------------------------------------------------------- OMIM
def resolve_omim(ids):
    key = ENV["OMIM_API_KEY"]
    ids = todo("omim", sorted(set(ids)))
    for batch in chunks(ids, 20):
        st, body = http.fetch("omim_batch", ",".join(batch), "https://api.omim.org/api/entry",
                              params={"mimNumber": ",".join(batch), "include": "geneMap,externalLinks",
                                      "format": "json", "apiKey": key})
        found = set()
        if st == 200:
            for x in json.loads(body)["omim"]["entryList"]:
                e = x["entry"]
                mim = str(e["mimNumber"])
                found.add(mim)
                gm = e.get("geneMap") or {}
                pm = [p["phenotypeMap"] for p in e.get("phenotypeMapList", []) or []]
                pm += [p["phenotypeMap"] for p in gm.get("phenotypeMapList", []) or []]
                el = e.get("externalLinks") or {}
                rec = {
                    "mim": mim, "prefix": e.get("prefix", ""), "status": e.get("status"),
                    "moved_to": e.get("movedTo"),
                    "title": (e.get("titles") or {}).get("preferredTitle", ""),
                    "gene_entry_symbols": [s for s in (gm.get("approvedGeneSymbols") or "").split(",") if s]
                    or [s.strip() for s in (gm.get("geneSymbols") or "").split(",")[:1] if s.strip()],
                    "phenotype_gene_symbols": sorted({s.strip() for p in pm if e.get("prefix") != "*"
                                                      for s in (p.get("approvedGeneSymbols") or "").split(",") if s.strip()}),
                    "gene_phenotypes": [{"pheno_mim": p.get("phenotypeMimNumber"), "phenotype": p.get("phenotype")}
                                        for p in pm],
                    "mondo": ["MONDO_" + m.strip().split(":")[-1].zfill(7) for m in (el.get("mondoIDs") or "").split(",") if m.strip()],
                }
                http.put("omim", mim, 200, json.dumps(rec))
        for mim in batch:
            if mim not in found and st == 200:
                http.put("omim", mim, 404, "")
        if st != 200:
            print(f"  OMIM batch failed ({st}) for {batch[:3]}...", file=sys.stderr)
    print(f"omim: {len(ids)} looked up", file=sys.stderr)


# --------------------------------------------------------------------------- PubMed
def _text(el):
    return "".join(el.itertext()).strip() if el is not None else ""


def resolve_pubmed(ids):
    key = ENV.get("NCBI_API_KEY")
    ids = todo("pubmed", sorted(set(i for i in ids if i.isdigit())))
    for n, batch in enumerate(chunks(ids, 200)):
        st, body = http.fetch("pubmed_batch", ",".join(batch[:3]) + f"...n={len(batch)}#{_h(batch)}",
                              "https://eutils.ncbi.nlm.nih.gov/entrez/eutils/efetch.fcgi",
                              data={"db": "pubmed", "id": ",".join(batch), "retmode": "xml",
                                    **({"api_key": key} if key else {})})
        if st != 200:
            print(f"  PubMed batch failed ({st})", file=sys.stderr)
            continue
        root = ET.fromstring(body)
        found = set()
        for art in root.findall(".//PubmedArticle"):
            pmid = _text(art.find(".//MedlineCitation/PMID"))
            found.add(pmid)
            a = art.find(".//Article")
            year = _text(art.find(".//Article/Journal/JournalIssue/PubDate/Year")) or \
                _text(art.find(".//Article/Journal/JournalIssue/PubDate/MedlineDate"))[:4]
            rec = {
                "pmid": pmid,
                "title": _text(a.find("ArticleTitle")) if a is not None else "",
                "abstract": " ".join(_text(x) for x in art.findall(".//Abstract/AbstractText")),
                "journal": _text(art.find(".//Journal/Title")),
                "year": year,
                "pub_types": [_text(x) for x in art.findall(".//PublicationTypeList/PublicationType")],
                "mesh": [{"ui": x.find("DescriptorName").get("UI"), "name": _text(x.find("DescriptorName")),
                          "major": x.find("DescriptorName").get("MajorTopicYN") == "Y",
                          "qual": [_text(q) for q in x.findall("QualifierName")]}
                         for x in art.findall(".//MeshHeadingList/MeshHeading")],
                "retracted": any(c.get("RefType") == "RetractionIn"
                                 for c in art.findall(".//CommentsCorrectionsList/CommentsCorrections")),
            }
            http.put("pubmed", pmid, 200, json.dumps(rec))
        for pmid in batch:
            if pmid not in found:
                http.put("pubmed", pmid, 404, "")
        if n % 10 == 0:
            print(f"  pubmed batch {n + 1}/{(len(ids) + 199) // 200}", file=sys.stderr)
    print(f"pubmed: {len(ids)} looked up", file=sys.stderr)


# --------------------------------------------------------------------------- DOIs
def norm_doi(d):
    d = d.strip().lower()
    d = re.sub(r"^(https?://(dx\.)?doi\.org/|doi:)", "", d)
    d = re.sub(r"(/full|/abstract|/pdf|/epdf|\.pdf|/fulltext)$", "", d)
    return d.rstrip(".);,")


def _abstract(inv):
    if not inv:
        return ""
    pos = sorted((p, w) for w, ps in inv.items() for p in ps)
    return " ".join(w for _, w in pos)


def resolve_doi(ids):
    """Crossref first (metadata); if Crossref has no record, ask the DOI registry itself (doi.org handle API,
    covers every registration agency). Only a DOI unknown to doi.org is labelled not found.
    OpenAlex records cached by the first run are kept; OpenAlex isn't queried again (key-less budget limit)."""
    ids = todo("doi", sorted(set(norm_doi(i) for i in ids if i)))
    for n, d in enumerate(ids):
        st2, body2 = http.fetch("crossref", d, "https://api.crossref.org/works/" + d)
        if st2 == 200:
            m = json.loads(body2)["message"]
            rec = {"doi": d, "source": "crossref", "title": " ".join(m.get("title") or []),
                   "year": ((m.get("issued") or {}).get("date-parts") or [[None]])[0][0],
                   "type": m.get("type"), "pmid": "", "retracted": False,
                   "abstract": re.sub(r"<[^>]+>", " ", m.get("abstract") or "")}
            http.put("doi", d, 200, json.dumps(rec))
        elif st2 in (404, 410):
            st3, body3 = http.fetch("doi_handle", d, "https://doi.org/api/handles/" + d)
            code = json.loads(body3).get("responseCode") if st3 == 200 and body3 else None
            if code == 1:
                http.put("doi", d, 200, json.dumps({"doi": d, "source": "doi.org", "title": "", "year": None,
                                                    "type": "registered_non_crossref", "pmid": "",
                                                    "retracted": False, "abstract": ""}))
            elif code == 100 or st3 == 404:
                http.put("doi", d, 404, "")
        if n % 500 == 0:
            print(f"  doi {n + 1}/{len(ids)}", file=sys.stderr)
    print(f"doi: {len(ids)} looked up", file=sys.stderr)



# --------------------------------------------------------------------------- DOI enrichment (OpenAlex with key, then PubMed)
def enrich_doi():
    """For DOIs found via Crossref/doi.org: get abstract + PubMed ID from OpenAlex (keyed), then fetch those
    PubMed records (MeSH, publication types). Also fetches PubMed records for OpenAlex-derived PMIDs."""
    key = ENV.get("OPENALEX_API_KEY")
    rows = http.db.execute("SELECT key, body FROM cache WHERE source='doi' AND status=200").fetchall()
    recs = {k: json.loads(b) for k, b in rows}
    need = sorted(d for d, r in recs.items() if r.get("source") != "openalex" and not r.get("enriched"))
    print(f"doi enrichment via OpenAlex: {len(need)} DOIs", file=sys.stderr)
    for n, batch in enumerate(chunks(need, 50)):
        safe = [d for d in batch if "|" not in d and "," not in d]
        st, body = http.fetch("openalex_batch_keyed", f"{batch[0]}...n={len(batch)}#{_h(batch)}",
                              "https://api.openalex.org/works",
                              params={"filter": "doi:" + "|".join(safe), "per-page": 50, "api_key": key,
                                      "select": "doi,title,publication_year,ids,is_retracted,abstract_inverted_index"})
        got = {}
        if st == 200:
            for w in json.loads(body).get("results", []):
                got[norm_doi(w.get("doi") or "")] = w
        for d in batch:
            r = recs[d]
            w = got.get(d)
            if w:
                r["pmid"] = ((w.get("ids") or {}).get("pmid") or "").rsplit("/", 1)[-1]
                r["abstract"] = r.get("abstract") or _abstract(w.get("abstract_inverted_index"))
                r["title"] = r.get("title") or w.get("title") or ""
                r["retracted"] = bool(w.get("is_retracted")) or r.get("retracted", False)
            r["enriched"] = st == 200
            http.put("doi", d, 200, json.dumps(r))
        if n % 20 == 0:
            print(f"  openalex batch {n + 1}/{(len(need) + 49) // 50}", file=sys.stderr)
    pm = [json.loads(b).get("pmid") for (b,) in http.db.execute("SELECT body FROM cache WHERE source='doi' AND status=200")]
    resolve_pubmed([p for p in pm if p])

# --------------------------------------------------------------------------- OLS (EFO / MONDO -> MeSH)
def resolve_ols(ids):
    ids = todo("ols", sorted(set(ids)))
    for i, t in enumerate(ids):
        onto = t.split("_")[0].split(":")[0].lower()
        obo = t.replace(":", "_")
        if onto not in ("efo", "mondo", "orphanet", "hp", "doid", "go", "ncit"):
            onto = "efo"
        st, body = http.fetch("ols_raw", obo, f"https://www.ebi.ac.uk/ols4/api/ontologies/{onto}/terms",
                              params={"obo_id": obo.replace("_", ":", 1)})
        rec = None
        if st == 200:
            terms = (json.loads(body).get("_embedded") or {}).get("terms") or []
            if terms:
                tt = terms[0]
                xr = (tt.get("annotation") or {}).get("database_cross_reference") or []
                xr += [f"{x.get('database')}:{x.get('id')}" for x in (tt.get("obo_xref") or []) if x.get("database")]
                rec = {"id": obo, "label": tt.get("label"), "obsolete": tt.get("is_obsolete", False),
                       "mesh": sorted({x.split(":", 1)[1] for x in xr if x.upper().startswith("MESH:")}),
                       "mondo": sorted({x.replace(":", "_") for x in xr if x.upper().startswith("MONDO:")})}
        http.put("ols", t, 200 if rec else 404, json.dumps(rec) if rec else "")
        if i % 200 == 0:
            print(f"  ols {i + 1}/{len(ids)}", file=sys.stderr)
    print(f"ols: {len(ids)} looked up", file=sys.stderr)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("which", nargs="*", default=["omim", "pubmed", "doi", "ols"])
    ap.add_argument("--pairs")
    args = ap.parse_args()
    only = set(args.pairs.split(",")) if args.pairs else None
    refs = [r for r in csv.DictReader(open(RESULTS / "refs.tsv"), delimiter="\t")
            if not only or r["pair"] in only]
    by = {}
    for r in refs:
        by.setdefault(r["kind"], []).append(r["ident"])
    if "omim" in args.which:
        resolve_omim(by.get("omim", []))
    if "pubmed" in args.which:
        resolve_pubmed(by.get("pmid", []))
    if "doi" in args.which:
        resolve_doi(by.get("doi", []))
    if "enrich" in args.which:
        enrich_doi()
    if "ols" in args.which:
        traits = [t for t in by.get("trait_page", []) if re.match(r"^(EFO|MONDO|Orphanet|HP|DOID)[_:]", t)]
        # OMIM phenotype entries -> their MONDO ids
        for mim in set(by.get("omim", [])):
            c = http.get_cached("omim", mim)
            if c and c[0] == 200:
                traits += [m.replace(":", "_") for m in json.loads(c[1])["mondo"]]
        resolve_ols(traits)


if __name__ == "__main__":
    main()
