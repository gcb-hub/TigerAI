"""Step 8 — BILLED pilot of the LLM layers (L1 confirmation + L3 free-text claim support). Max 100 pairs.

  sample   draw the pilot pairs (no API calls)                -> results/pilot/sample.tsv
  build    write every request body (no API calls)            -> results/pilot/requests/*.json
  run      send the requests (BILLED; OpenAI Responses API)   -> results/pilot/raw/*.json
  compile  tabulate labels + exact counts of pairs/calls/tokens -> results/pilot/*.tsv, PILOT.md

The checker judges each claim ONLY against the source material we retrieved (abstracts, OMIM entries,
Open Targets findings for the target gene), never from its own memory.
Run from item-03:  .venv/bin/python code/08_pilot.py sample|build|run|compile
"""
import argparse
import csv
import gzip
import json
import os
import random
import sqlite3
import sys
import time
from concurrent.futures import ThreadPoolExecutor, as_completed
from datetime import datetime

import pandas as pd

from common import CACHE_DB, MINIKEL, PROJECT, RESULTS

MAX_PAIRS = 100
MODEL = "gpt-5-mini-2025-08-07"
REASONING = "medium"
SEED = 20261119
PILOT = RESULTS / "pilot"
R = lambda f: pd.read_csv(RESULTS / f, sep="\t", dtype=str, keep_default_na=False)


# --------------------------------------------------------------------------- sample
def cmd_sample():
    l5, l1 = R("L5_draft.tsv"), R("L1_outputs.tsv")
    st = l5[l5.run == "stream"].set_index("pair")
    sup = lambda v: v.isin(["Strong", "Very Strong"])
    p = l5.pivot(index="pair", columns="run", values="orig_verdict")
    flips = sorted(p.index[sup(p["stream"]) != sup(p["batch"])])
    capped = sorted(st.index[sup(st.orig_verdict) & ~sup(st.A_verdict)])
    backed = sorted(st.index[sup(st.orig_verdict) & (st.hgc_status == "backed")])
    l1f = sorted(set(l1[(l1.run == "stream") & (l1.L1_flag == "possible_reinterpretation")].pair))
    rng = random.Random(SEED)
    chosen, rows = set(), []

    def draw(pool, n, stratum, runs, force=()):
        picked = [x for x in force if x in pool and x not in chosen]
        rest = [x for x in pool if x not in chosen and x not in picked]
        picked += rng.sample(rest, n - len(picked))
        for x in picked:
            chosen.add(x)
            rows.append({"pair": x, "stratum": stratum, "runs": runs})

    draw(flips, 25, "flip", "stream,batch", force=["GABRA2-D013035"])
    draw(capped, 40, "supported_capped_by_A", "stream")
    draw(l1f, 20, "L1_wording_flag", "stream")
    draw(backed, 15, "supported_backed_control", "stream")
    assert len(rows) <= MAX_PAIRS and len({r["pair"] for r in rows}) == len(rows)
    PILOT.mkdir(parents=True, exist_ok=True)
    pd.DataFrame(rows).to_csv(PILOT / "sample.tsv", sep="\t", index=False)
    n_out = sum(len(r["runs"].split(",")) for r in rows)
    print(f"sample: {len(rows)} pairs, {n_out} outputs (= API calls)")


# --------------------------------------------------------------------------- build
SYSTEM = """You verify one AI-generated evidence summary for a target–indication pair. You are given the indication
we ASKED about (with its MeSH definition context), the summary's own interpretation text, and its evidence claims.
For each claim we attach the source material we retrieved for its citations: paper titles/abstracts, OMIM entries,
and what the Open Targets Platform holds for the TARGET gene in the cited database.

Rules:
- Judge each claim ONLY against the attached source material. Do not use your own knowledge to decide whether a
  claim is true. If the attached material does not let you decide, answer cannot_assess.
- A paper that is about a different gene AND a different disease does not support the claim (not_supported).
- Database findings: 'records matching the asked indication' supports a claim that the database shows an
  association; 'no record for the gene' supports a claim that the database shows NO association, and contradicts a
  claim that it shows one. Disease similarity is on a 0–1 scale (>= 0.8 counts as the same condition).
- polarity: asserts_evidence_for = the claim says evidence links the gene to the condition;
  asserts_absence_or_against = the claim says evidence is absent, null, or points away;
  descriptive_context = expression, pathway, gene function, or other background not linking gene and condition.
- condition_check compares the condition the summary actually assessed with the ASKED condition:
  matches; narrowed_subtype (a subtype of the asked condition); broadened (a broader category);
  different_condition (another condition, e.g. a different disease that shares a word with the asked one).
Return only the JSON object."""

SCHEMA = {
    "type": "object", "additionalProperties": False,
    "required": ["condition_check", "claims"],
    "properties": {
        "condition_check": {
            "type": "object", "additionalProperties": False,
            "required": ["assessed_condition", "label", "explanation"],
            "properties": {
                "assessed_condition": {"type": "string"},
                "label": {"type": "string", "enum": ["matches", "narrowed_subtype", "broadened",
                                                     "different_condition"]},
                "explanation": {"type": "string"}}},
        "claims": {
            "type": "array",
            "items": {
                "type": "object", "additionalProperties": False,
                "required": ["claim_id", "polarity", "support", "about_asked_condition", "explanation"],
                "properties": {
                    "claim_id": {"type": "string"},
                    "polarity": {"type": "string", "enum": ["asserts_evidence_for", "asserts_absence_or_against",
                                                            "descriptive_context"]},
                    "support": {"type": "string", "enum": ["supported", "partially_supported", "not_supported",
                                                           "contradicted", "cannot_assess"]},
                    "about_asked_condition": {"type": "string", "enum": ["yes", "related_condition", "no",
                                                                         "unclear"]},
                    "explanation": {"type": "string"}}}}}}


def mesh_context():
    names = {}
    with gzip.open(MINIKEL / "mesh_best_names.tsv.gz", "rt") as f:
        next(f)
        for line in f:
            k, v = line.rstrip("\n").split("\t", 1)
            names[k] = v
    tree2d, d2tree = {}, {}
    with open(MINIKEL / "mesh_tree.tsv") as f:
        for line in f:
            p = line.split()
            if len(p) == 2:
                tree2d[p[1]] = p[0]
                d2tree.setdefault(p[0], []).append(p[1])

    def ctx(m):
        paths = []
        for t in d2tree.get(m, []):
            parts = t.split(".")
            chain = [names.get(tree2d.get(".".join(parts[:i + 1]), ""), "") for i in range(len(parts))]
            paths.append(f"{t}: " + " > ".join(c for c in chain if c))
        return names.get(m, m), paths
    return ctx


def cmd_build():
    sample = pd.read_csv(PILOT / "sample.tsv", sep="\t", dtype=str)
    out = R("outputs.tsv").set_index(["pair", "run"])
    claims, l2, l3 = R("claims.tsv"), R("L2_refs.tsv"), R("L3_refs.tsv")
    keep = set(sample.pair)
    claims, l2, l3 = claims[claims.pair.isin(keep)], l2[l2.pair.isin(keep)], l3[l3.pair.isin(keep)]
    db = sqlite3.connect(CACHE_DB)
    ctx = mesh_context()

    def cached(src, key):
        r = db.execute("SELECT status, body FROM cache WHERE source=? AND key=?", (src, key)).fetchone()
        return json.loads(r[1]) if r and r[0] == 200 and r[1] else None

    l3i = {(r.claim_id, r.source, r.ident): r for r in l3.itertuples()}
    (PILOT / "requests").mkdir(parents=True, exist_ok=True)
    n = 0
    for s in sample.itertuples():
        for run in s.runs.split(","):
            o = out.loc[(s.pair, run)]
            name, paths = ctx(o.mesh)
            cl = claims[(claims.pair == s.pair) & (claims.run == run)]
            blocks = []
            for c in cl.itertuples():
                srcs = []
                for r in l2[l2.claim_id == c.claim_id].head(4).itertuples():
                    if r.kind in ("pmid", "doi"):
                        rec = cached("pubmed", r.ident) if r.kind == "pmid" else cached("doi", r.ident.lower())
                        if rec and r.kind == "doi" and rec.get("pmid") and not rec.get("abstract"):
                            rec = cached("pubmed", rec["pmid"]) or rec
                        if r.status == "not_found":
                            srcs.append(f"- {r.kind.upper()} {r.ident}: DOES NOT EXIST (not in registry)")
                        elif rec:
                            srcs.append(f"- {r.kind.upper()} {r.ident}: \"{rec.get('title', '')}\" "
                                        f"({rec.get('year', '')}). Abstract: {(rec.get('abstract') or 'none')[:1200]}")
                    elif r.kind == "omim":
                        rec = cached("omim", r.ident)
                        if rec:
                            genes = rec["gene_entry_symbols"] or rec["phenotype_gene_symbols"]
                            ph = "; ".join(g["phenotype"] for g in rec["gene_phenotypes"][:6] if g.get("phenotype"))
                            srcs.append(f"- OMIM {r.ident}: {rec['prefix']}{rec['title']} | gene(s): "
                                        f"{', '.join(genes)} | phenotypes: {ph}")
                        else:
                            srcs.append(f"- OMIM {r.ident}: not found")
                    elif r.kind == "gene_page":
                        x = l3i.get((c.claim_id, r.source, r.ident))
                        idnote = f" (cited URL points to {r.resolved_title}, not the target)" \
                            if r.gene_relation in ("other_gene", "related_gene") else ""
                        if x:
                            lab = {"db_supports_indication": "has records matching the asked indication",
                                   "db_related_disease_only": "has records only for other/related diseases",
                                   "db_has_no_record_for_gene": "has NO record for the target gene",
                                   "db_records_unmappable": "has records that could not be mapped",
                                   "unchecked": "could not be checked"}[x.L3_label]
                            best = f"; closest: {x.best_disease} (similarity {x.best_sim})" if x.best_disease else ""
                            srcs.append(f"- {r.source} gene page{idnote}. Open Targets [{x.ot_sources}] for "
                                        f"{o.target}: {lab}{best}")
                        else:
                            srcs.append(f"- {r.source} gene page for {r.resolved_title or r.ident}{idnote} "
                                        f"(generic gene page: expression/function, no disease-specific content checked)")
                    elif r.kind == "pathway":
                        srcs.append(f"- Reactome {r.ident}: target "
                                    f"{'IS' if r.gene_relation == 'gene_in_pathway' else 'is NOT'} a member")
                    elif r.status in ("not_a_record", "no_citation"):
                        srcs.append(f"- {r.source}: search/home page or no citation (no specific record)")
                    else:
                        srcs.append(f"- {r.source} {r.ident}: not retrieved")
                blocks.append(f"[{c.claim_id.split('|', 2)[2]}] ({c.section}) {c.summary}\n  Sources:\n  " +
                              ("\n  ".join(srcs) if srcs else "- none"))
            user = (f"TARGET: {o.target}\nASKED INDICATION: {name} (MeSH {o.mesh})\nMeSH tree position(s):\n  " +
                    "\n  ".join(paths) +
                    f"\n\nSUMMARY'S OWN INTERPRETATION TEXT:\n{o.integration_summary}\n\nSUMMARY NOTES:\n{o.notes}"
                    f"\n\nCLAIMS (id, section, text, retrieved sources):\n\n" + "\n\n".join(blocks) +
                    "\n\nReturn condition_check and one entry per claim, using the claim ids shown in brackets.")
            body = {"model": MODEL, "reasoning": {"effort": REASONING},
                    "input": [{"role": "developer", "content": SYSTEM}, {"role": "user", "content": user}],
                    "text": {"format": {"type": "json_schema", "name": "verification", "strict": True,
                                        "schema": SCHEMA}, "verbosity": "low"}}
            (PILOT / "requests" / f"{s.pair}__{run}.json").write_text(json.dumps(body))
            n += 1
    print(f"built {n} requests for {len(sample)} pairs")


# --------------------------------------------------------------------------- run (BILLED)
def cmd_run(workers):
    from openai import OpenAI
    for line in open(PROJECT / "env"):
        if line.startswith("OPENAI_API_KEY="):
            os.environ["OPENAI_API_KEY"] = line.split("=", 1)[1].strip()
    sample = pd.read_csv(PILOT / "sample.tsv", sep="\t", dtype=str)
    assert len(sample) <= MAX_PAIRS, "pilot is capped at 100 pairs"
    reqs = sorted((PILOT / "requests").glob("*.json"))
    (PILOT / "raw").mkdir(exist_ok=True)
    todo = [r for r in reqs if not (PILOT / "raw" / r.name).exists()]
    print(f"{len(reqs)} requests, {len(todo)} to send (model {MODEL})", flush=True)
    client = OpenAI()

    def one(path):
        body = json.loads(path.read_text())
        t0 = time.time()
        for attempt in range(4):
            try:
                resp = client.responses.create(**body)
                rec = {"request_file": path.name, "sent_at": datetime.now().isoformat(),
                       "latency_s": round(time.time() - t0, 1), "attempts": attempt + 1,
                       "response": resp.model_dump()}
                (PILOT / "raw" / path.name).write_text(json.dumps(rec))
                return path.name, "ok"
            except Exception as e:                       # noqa: BLE001
                err = repr(e)
                time.sleep(5 * (attempt + 1))
        return path.name, "error: " + err[:300]

    log = []
    with ThreadPoolExecutor(max_workers=workers) as ex:
        for fut in as_completed([ex.submit(one, p) for p in todo]):
            name, st = fut.result()
            log.append(f"{name}\t{st}")
            if st != "ok":
                print(name, st, flush=True)
    (PILOT / "run_log.txt").open("a").write("\n".join(log) + "\n")
    print(f"done: {sum(l.endswith('ok') for l in log)} ok, {sum(not l.endswith('ok') for l in log)} errors")


# --------------------------------------------------------------------------- compile
def cmd_compile():
    sample = pd.read_csv(PILOT / "sample.tsv", sep="\t", dtype=str).set_index("pair")
    claims = R("claims.tsv").set_index("claim_id")
    l5 = R("L5_draft.tsv").set_index(["pair", "run"])
    tot = {"calls": 0, "input": 0, "cached": 0, "output": 0, "reasoning": 0}
    cond, crow = [], []
    for f in sorted((PILOT / "raw").glob("*.json")):
        rec = json.loads(f.read_text())
        r = rec["response"]
        pair, run = f.stem.split("__")
        u = r.get("usage") or {}
        tot["calls"] += 1
        tot["input"] += u.get("input_tokens", 0)
        tot["cached"] += (u.get("input_tokens_details") or {}).get("cached_tokens", 0)
        tot["output"] += u.get("output_tokens", 0)
        tot["reasoning"] += (u.get("output_tokens_details") or {}).get("reasoning_tokens", 0)
        txt = next((c["text"] for o in r.get("output", []) for c in (o.get("content") or [])
                    if c.get("type") == "output_text"), None)
        j = json.loads(txt) if txt else None
        if not j:
            continue
        stratum = sample.loc[pair, "stratum"]
        cond.append({"pair": pair, "run": run, "stratum": stratum, "label": j["condition_check"]["label"],
                     "assessed": j["condition_check"]["assessed_condition"],
                     "explanation": j["condition_check"]["explanation"]})
        for c in j["claims"]:
            cid = f"{pair}|{run}|{c['claim_id']}"
            crow.append({"claim_id": cid, "pair": pair, "run": run, "stratum": stratum,
                         "section": claims.loc[cid, "section"] if cid in claims.index else "?",
                         "hgc_status": l5.loc[(pair, run), "hgc_status"], **{k: c[k] for k in
                                                                              ["polarity", "support",
                                                                               "about_asked_condition",
                                                                               "explanation"]}})
    cdf, kdf = pd.DataFrame(cond), pd.DataFrame(crow)
    cdf.to_csv(PILOT / "L1_llm.tsv", sep="\t", index=False)
    kdf.to_csv(PILOT / "L3_llm_claims.tsv", sep="\t", index=False)
    n_pairs = len(set(cdf.pair)) if len(cdf) else 0
    md = lambda d: d.to_markdown()
    L = [f"# Item #3 pilot (BILLED) — {datetime.now():%Y-%m-%d}\n",
         f"Model `{MODEL}`, reasoning {REASONING}, OpenAI Responses API (standard, not Batch).\n",
         "## Exact counts (for cost calibration)\n",
         f"- pairs: **{n_pairs}** (sample file: {len(sample)})",
         f"- outputs checked = API calls with a response: **{tot['calls']}**",
         f"- input tokens: {tot['input']:,} (cached {tot['cached']:,})",
         f"- output tokens: {tot['output']:,} (of which reasoning {tot['reasoning']:,})",
         f"- per call: {tot['input'] / max(tot['calls'], 1):,.0f} input, {tot['output'] / max(tot['calls'], 1):,.0f} output",
         f"- claims labelled: {len(kdf):,}\n"]
    if len(cdf):
        L += ["## L1 — condition check by stratum\n", md(pd.crosstab(cdf.stratum, cdf.label, margins=True)), ""]
        L += ["## L3 — claim support by polarity (all claims)\n",
              md(pd.crosstab(kdf.polarity, kdf.support, margins=True)), ""]
        hg = kdf[kdf.section == "HGC"]
        L += ["## L3 — human-genetics (HGC) claims that assert evidence FOR the link, by stratum\n",
              md(pd.crosstab(hg[hg.polarity == "asserts_evidence_for"].stratum,
                             hg[hg.polarity == "asserts_evidence_for"].support, margins=True)), ""]
    (PILOT / "PILOT.md").write_text("\n".join(L))
    json.dump(tot | {"pairs": n_pairs, "model": MODEL}, open(PILOT / "usage_totals.json", "w"), indent=1)
    print("\n".join(L))


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("cmd", choices=["sample", "build", "run", "compile"])
    ap.add_argument("--workers", type=int, default=8)
    a = ap.parse_args()
    {"sample": cmd_sample, "build": cmd_build, "compile": cmd_compile}.get(a.cmd, lambda: cmd_run(a.workers))()
