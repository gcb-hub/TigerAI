"""Shared helpers for the item #3 verification layers.

Nothing in this module calls a billed service. External calls go through `cached_get` /
`cached_post`, which store every response (with its retrieval time) in cache/http_cache.sqlite,
so reruns are free, offline and reproducible.
"""
import gzip
import json
import os
import re
import sqlite3
import time
from pathlib import Path

import requests

ROOT = Path(__file__).resolve().parents[1]            # revision/item-03
PROJECT = ROOT.parents[1]                             # result-query-openai
CACHE_DB = ROOT / "cache" / "http_cache.sqlite"
REF = ROOT / "reference"
MINIKEL = PROJECT / "genetic_support-main" / "data"

# Cohort switch (default = the 13k benchmark, unchanged). ITEM03_COHORT=postcutoff runs every layer on the 6,819
# post-cutoff outputs of item #5 (one GPT-5 output per pair, symlinked in inputs_postcutoff/ by
# code/17_postcutoff_inputs.py) and writes to results_postcutoff/. That single run is labelled "stream" so the
# scripts that read the primary run (L3 LLM, L5, clean) work unchanged; in this cohort it means "primary output".
COHORT = os.environ.get("ITEM03_COHORT", "benchmark")
if COHORT == "postcutoff":
    RESULTS = ROOT / "results_postcutoff"
    RUNS = {"stream": ROOT / "inputs_postcutoff"}
elif COHORT == "benchmark":
    RESULTS = ROOT / "results"
    RUNS = {"stream": PROJECT / "result" / "pooled", "batch": PROJECT / "result" / "batch"}
else:
    raise SystemExit(f"unknown ITEM03_COHORT={COHORT!r}")
SECTIONS = ["HGC", "BIO_COH", "FUNC_ANIMAL", "CONSISTENCY"]


# --------------------------------------------------------------------------- env / keys
def load_env():
    env = {}
    p = ROOT / ".env"
    if p.exists():
        for line in p.read_text().splitlines():
            line = line.strip()
            if line and not line.startswith("#") and "=" in line:
                k, v = line.split("=", 1)
                env[k.strip()] = v.strip().strip('"').strip("'")
    return env


# --------------------------------------------------------------------------- outputs
def parse_output(path):
    """Return (metadata, parsed_json or None, raw_text)."""
    d = json.loads(Path(path).read_text())
    txt = None
    for o in d.get("response", {}).get("output", []) or []:
        for c in o.get("content", []) or []:
            if c.get("type") == "output_text":
                txt = c.get("text")
    j = None
    if txt:
        m = re.search(r"\{.*\}", txt, re.S)
        if m:
            try:
                j = json.loads(m.group(0))
            except json.JSONDecodeError:
                j = None
    return d.get("metadata", {}), j, txt


# --------------------------------------------------------------------------- HGNC gene index
class GeneIndex:
    """Maps any gene identifier seen in citations to HGNC approved symbol(s)."""

    def __init__(self, path=REF / "hgnc_complete_set.txt"):
        import csv
        self.by_symbol, self.by_alias = {}, {}
        self.by_id = {}          # 'ENSG..', 'HGNC:..', 'NCBIGene:..', 'UniProt:..', 'MGI:..', 'OMIM:..' -> set(symbols)
        self.rec = {}
        with open(path, newline="", encoding="utf-8") as f:
            for r in csv.DictReader(f, delimiter="\t"):
                if r["status"] != "Approved":
                    continue
                s = r["symbol"]
                self.rec[s] = r
                self.by_symbol[s.upper()] = s
                for a in (r["alias_symbol"] + "|" + r["prev_symbol"]).split("|"):
                    if a:
                        self.by_alias.setdefault(a.upper(), set()).add(s)

                def add(key):
                    self.by_id.setdefault(key, set()).add(s)
                add(r["hgnc_id"])
                if r["entrez_id"]:
                    add("NCBIGene:" + r["entrez_id"])
                if r["ensembl_gene_id"]:
                    add(r["ensembl_gene_id"])
                for u in r["uniprot_ids"].split("|"):
                    if u:
                        add("UniProt:" + u)
                for m in r["mgd_id"].split("|"):
                    if m:
                        add(m)               # already 'MGI:nnnn'
                for o in r["omim_id"].split("|"):
                    if o:
                        add("OMIM:" + o)

    def symbols_for_symbol(self, sym):
        """Approved symbol(s) a symbol string can refer to (approved first, then alias/previous)."""
        u = sym.upper()
        if u in self.by_symbol:
            return {self.by_symbol[u]}
        return set(self.by_alias.get(u, set()))

    def symbols_for_id(self, key):
        return set(self.by_id.get(key, set()))

    def gene_groups(self, sym):
        r = self.rec.get(sym)
        return set(g for g in (r["gene_group_id"].split("|") if r else []) if g)

    def mention_terms(self, sym):
        """Strings whose presence in a title/abstract counts as mentioning the gene."""
        r = self.rec.get(sym)
        terms = {sym}
        if r:
            for a in (r["alias_symbol"] + "|" + r["prev_symbol"]).split("|"):
                if len(a) >= 3:
                    terms.add(a)
        return terms


def mentions_gene(text, terms):
    if not text:
        return False
    for t in terms:
        if re.search(r"(?<![A-Za-z0-9])" + re.escape(t) + r"(?![A-Za-z0-9])", text, re.I if len(t) > 5 else 0):
            return True
    return False


# --------------------------------------------------------------------------- MeSH (Minikel files)
def load_mesh():
    names, trees = {}, {}
    with gzip.open(MINIKEL / "mesh_best_names.tsv.gz", "rt") as f:
        next(f)
        for line in f:
            k, v = line.rstrip("\n").split("\t", 1)
            names[k] = v
    with open(MINIKEL / "mesh_tree.tsv") as f:
        for line in f:
            parts = line.split()
            if len(parts) == 2:
                trees.setdefault(parts[0], []).append(parts[1])
    return names, trees


def load_similarity(asked_ids):
    """sim[(asked, other)] from Minikel's sim.tsv.gz, restricted to the asked indications."""
    asked = set(asked_ids)
    sim = {}
    with gzip.open(MINIKEL / "sim.tsv.gz", "rt") as f:
        next(f)
        for line in f:
            a, b, s = line.rstrip("\n").split("\t")
            if a in asked:
                sim[(a, b)] = max(float(s), sim.get((a, b), 0.0))
            if b in asked:
                sim[(b, a)] = max(float(s), sim.get((b, a), 0.0))
    for a in asked:
        sim[(a, a)] = 1.0
    return sim


# --------------------------------------------------------------------------- HTTP cache
class Http:
    def __init__(self, min_interval=None):
        CACHE_DB.parent.mkdir(exist_ok=True)
        self.db = sqlite3.connect(CACHE_DB)
        self.db.execute("CREATE TABLE IF NOT EXISTS cache (source TEXT, key TEXT, status INTEGER, body TEXT, "
                        "fetched_at TEXT, PRIMARY KEY (source, key))")
        self.s = requests.Session()
        self.s.headers["User-Agent"] = "item03-verification/0.1 (academic research client)"
        self.min_interval = min_interval or {}
        self.last = {}

    def get_cached(self, source, key):
        r = self.db.execute("SELECT status, body FROM cache WHERE source=? AND key=?", (source, key)).fetchone()
        return (r[0], r[1]) if r else None

    def put(self, source, key, status, body):
        self.db.execute("INSERT OR REPLACE INTO cache VALUES (?,?,?,?,?)",
                        (source, key, status, body, time.strftime("%Y-%m-%dT%H:%M:%S")))
        self.db.commit()

    def _throttle(self, source):
        gap = self.min_interval.get(source, 0.2)
        dt = time.time() - self.last.get(source, 0)
        if dt < gap:
            time.sleep(gap - dt)
        self.last[source] = time.time()

    def fetch(self, source, key, url, params=None, data=None, retries=4):
        """Fetch once; cache 200/404/410 responses. `key` is what the cache is keyed on (never the API key)."""
        hit = self.get_cached(source, key)
        if hit is not None:
            return hit
        for attempt in range(retries):
            self._throttle(source)
            try:
                if data is not None:
                    resp = self.s.post(url, params=params, data=data, timeout=60)
                else:
                    resp = self.s.get(url, params=params, timeout=60)
            except requests.RequestException:
                time.sleep(2 ** attempt)
                continue
            if resp.status_code in (429, 500, 502, 503, 504):
                time.sleep(2 ** attempt + 1)
                continue
            if resp.status_code in (200, 404, 410):
                self.put(source, key, resp.status_code, resp.text)
            return resp.status_code, resp.text
        return None, None
