"""Step 10 — L3 LLM claim check, STREAMING outputs only (BILLED via batch_runner.py).

  sample  --n 100            random streaming pairs for the cost pilot     -> <dir>/sample.tsv
  build   <dir> [--all]      request bodies (no API calls)                  -> <dir>/requests/
  count   <dir>              exact input tokens (OpenAI free count endpoint)
  compile <dir>              labels + exact pair/call/token counts         -> <dir>/claims.tsv, SUMMARY.md
Send with:  batch_runner.py run <dir> --max-requests <N>

Changes vs the first pilot (08_pilot.py): no condition check (L1 does that now); database citations list the
diseases Open Targets actually holds for the gene in that source, and state that similarity is to the ASKED
indication (fixes the GABRA2/PanelApp misreading).
"""
import argparse
import importlib.util
import json
import random
import sqlite3
from datetime import datetime
from pathlib import Path

import pandas as pd

from common import CACHE_DB, RESULTS, GeneIndex

MODEL = "gpt-5-mini-2025-08-07"
REASONING = "medium"
SEED = 20261120
R = lambda f: pd.read_csv(RESULTS / f, sep="\t", dtype=str, keep_default_na=False)
_spec = importlib.util.spec_from_file_location("l3s", Path(__file__).with_name("05_l3_structured.py"))
l3s = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(l3s)

SYSTEM = """You verify the evidence claims in one AI-generated evidence summary for a target gene and an ASKED
indication. For each claim we attach the source material we retrieved for its citations: paper titles/abstracts,
OMIM entries, Reactome membership, and what the Open Targets Platform holds for the TARGET gene in the cited database.

Rules:
- Judge each claim ONLY against the attached source material, never from your own knowledge. If the material does
  not let you decide, answer cannot_assess.
- A cited paper about a different gene AND a different disease does not support the claim (not_supported).
  A citation that does not exist supports nothing.
- Database findings list the diseases the database holds for the target gene. Use that list to judge what the
  claim says about that database. 'No record for the gene' supports a claim that the database shows no association
  and contradicts a claim that it shows one. Similarity values compare a disease with the ASKED indication
  (0–1; >= 0.8 counts as the same condition); they say nothing about other conditions the claim may mention.
- polarity: asserts_evidence_for = the claim says evidence links the gene to the condition;
  asserts_absence_or_against = the claim says evidence is absent, null, or points away;
  descriptive_context = expression, pathway, gene function or other background not linking gene and condition.
Return only the JSON object."""

SCHEMA = {"type": "object", "additionalProperties": False, "required": ["claims"],
          "properties": {"claims": {"type": "array", "items": {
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

LABELS = {"db_supports_indication": "HAS records matching the asked indication",
          "db_related_disease_only": "has records, but none matching the asked indication",
          "db_has_no_record_for_gene": "has NO record for the target gene",
          "db_records_unmappable": "has records that could not be mapped to MeSH",
          "unchecked": "could not be checked"}


def cmd_sample(d, n):
    pairs = sorted(R("outputs.tsv").query("run == 'stream'").pair)
    pick = random.Random(SEED).sample(pairs, n)
    d.mkdir(parents=True, exist_ok=True)
    pd.DataFrame({"pair": pick}).to_csv(d / "sample.tsv", sep="\t", index=False)
    print(f"sample: {len(pick)} streaming pairs -> {d / 'sample.tsv'}")


def cmd_build(d, all_pairs):
    out = R("outputs.tsv").query("run == 'stream'").set_index("pair")
    pairs = sorted(out.index) if all_pairs else list(pd.read_csv(d / "sample.tsv", sep="\t", dtype=str).pair)
    keep = set(pairs)
    claims = R("claims.tsv").query("run == 'stream'")
    l2 = R("L2_refs.tsv").query("run == 'stream'")
    l3 = R("L3_refs.tsv").query("run == 'stream'")
    claims, l2, l3 = claims[claims.pair.isin(keep)], l2[l2.pair.isin(keep)], l3[l3.pair.isin(keep)]
    l2g = {k: g for k, g in l2.groupby("claim_id")}
    l3i = {(r.claim_id, r.source, r.ident): r for r in l3.itertuples()}
    genes = GeneIndex()
    db = sqlite3.connect(CACHE_DB)
    mesh_names = __import__("common").load_mesh()[0]

    def cached(src, key):
        r = db.execute("SELECT status, body FROM cache WHERE source=? AND key=?", (src, key)).fetchone()
        return json.loads(r[1]) if r and r[0] == 200 and r[1] else None

    ot_rows = {}

    def top_diseases(target, sources, k=6):
        if target not in ot_rows:
            ensg = genes.rec.get(target, {}).get("ensembl_gene_id", "")
            rows, i = [], 0
            while ensg:
                page = db.execute("SELECT body FROM cache WHERE source='opentargets' AND key=?",
                                  (f"{ensg}#p{i}",)).fetchone()
                if not page:
                    break
                t = (json.loads(page[0]).get("data") or {}).get("target")
                if not t:
                    break
                rows += t["associatedDiseases"]["rows"]
                if len(rows) >= t["associatedDiseases"]["count"]:
                    break
                i += 1
            ot_rows[target] = rows
        hits = []
        for r in ot_rows[target]:
            s = max([x["score"] for x in r["datasourceScores"] if x["id"] in sources] or [0])
            if s > 0:
                hits.append((s, r["disease"]["name"]))
        return [n for _, n in sorted(hits, reverse=True)[:k]], len(hits)

    (d / "requests").mkdir(parents=True, exist_ok=True)
    by_pair = {k: g for k, g in claims.groupby("pair")}
    for pair in pairs:
        o = out.loc[pair]
        asked = mesh_names.get(o.mesh, o.indication_asked)
        blocks = []
        for c in by_pair.get(pair, pd.DataFrame()).itertuples():
            srcs = []
            for r in l2g.get(c.claim_id, pd.DataFrame()).head(4).itertuples():
                if r.kind in ("pmid", "doi"):
                    if r.status == "not_found":
                        srcs.append(f"- {r.kind.upper()} {r.ident}: DOES NOT EXIST")
                        continue
                    rec = cached("pubmed", r.ident) if r.kind == "pmid" else cached("doi", r.ident.lower())
                    if rec and r.kind == "doi" and rec.get("pmid") and not rec.get("abstract"):
                        rec = cached("pubmed", rec["pmid"]) or rec
                    if rec:
                        srcs.append(f"- {r.kind.upper()} {r.ident}: \"{rec.get('title', '')}\" ({rec.get('year', '')})."
                                    f" Abstract: {(rec.get('abstract') or 'none')[:1200]}")
                    else:
                        srcs.append(f"- {r.kind.upper()} {r.ident}: not retrieved")
                elif r.kind == "omim":
                    rec = cached("omim", r.ident)
                    if rec:
                        g = rec["gene_entry_symbols"] or rec["phenotype_gene_symbols"]
                        ph = "; ".join(x["phenotype"] for x in rec["gene_phenotypes"][:6] if x.get("phenotype"))
                        srcs.append(f"- OMIM {r.ident}: {rec['prefix']}{rec['title']} | gene(s): {', '.join(g)}"
                                    f" | phenotypes: {ph}")
                    else:
                        srcs.append(f"- OMIM {r.ident}: not found")
                elif r.kind == "gene_page":
                    x = l3i.get((c.claim_id, r.source, r.ident))
                    idnote = f" (the cited URL actually points to {r.resolved_title}, not {o.target})" \
                        if r.gene_relation in ("other_gene", "related_gene") else ""
                    if x:
                        top, n = top_diseases(o.target, l3s.SOURCE_MAP[r.source])
                        lst = f" Diseases it holds for {o.target} ({n} total; top by score): {'; '.join(top)}." \
                            if top else ""
                        best = f" Closest to the asked indication: {x.best_disease.split(' ', 1)[-1]} " \
                               f"(similarity {x.best_sim})." if x.best_disease else ""
                        srcs.append(f"- {r.source} gene page{idnote}. Open Targets [{x.ot_sources}] for {o.target}:"
                                    f" {LABELS[x.L3_label]} ({asked}).{lst}{best}")
                    else:
                        srcs.append(f"- {r.source} gene page for {r.resolved_title or r.ident}{idnote} (generic gene "
                                    f"page: expression/function; no disease-specific content retrieved)")
                elif r.kind == "pathway":
                    srcs.append(f"- Reactome {r.ident}: {o.target} "
                                f"{'IS' if r.gene_relation == 'gene_in_pathway' else 'is NOT'} a member")
                elif r.status in ("not_a_record", "no_citation"):
                    srcs.append(f"- {r.source}: search/home page or no citation (no specific record)")
                else:
                    srcs.append(f"- {r.source} {r.ident}: not retrieved")
            blocks.append(f"[{c.section}|{c.idx}] ({c.section}) {c.summary}\n  Sources:\n  " +
                          ("\n  ".join(srcs) if srcs else "- none"))
        user = (f"TARGET: {o.target}\nASKED INDICATION: {asked} (MeSH {o.mesh})\n\nCLAIMS (id, section, text, "
                f"retrieved sources):\n\n" + "\n\n".join(blocks) +
                "\n\nReturn one entry per claim, using the claim ids shown in brackets.")
        body = {"model": MODEL, "reasoning": {"effort": REASONING},
                "input": [{"role": "developer", "content": SYSTEM}, {"role": "user", "content": user}],
                "text": {"format": {"type": "json_schema", "name": "claim_check", "strict": True, "schema": SCHEMA},
                         "verbosity": "low"}}
        (d / "requests" / f"{pair}.json").write_text(json.dumps(body))
    print(f"built {len(pairs)} requests in {d / 'requests'}")


def cmd_count(d):
    c = __import__("batch_runner").client()
    tot, n = 0, 0
    for f in sorted((d / "requests").glob("*.json")):
        b = json.loads(f.read_text())
        tot += c.responses.input_tokens.count(model=b["model"], input=b["input"], text=b["text"],
                                              reasoning=b["reasoning"]).input_tokens
        n += 1
    print(f"{n} requests, input tokens {tot:,} (mean {tot / n:,.0f})")


def cmd_compile(d):
    claims = R("claims.tsv").query("run == 'stream'").set_index("claim_id")
    tot = {"calls": 0, "input": 0, "cached": 0, "output": 0, "reasoning": 0}
    rows = []
    for f in sorted((d / "raw").glob("*.json")):
        pair = f.stem
        rec = json.loads(f.read_text())
        r = rec["response"]
        u = r.get("usage") or {}
        tot["calls"] += 1
        tot["input"] += u.get("input_tokens", 0)
        tot["cached"] += (u.get("input_tokens_details") or {}).get("cached_tokens", 0)
        tot["output"] += u.get("output_tokens", 0)
        tot["reasoning"] += (u.get("output_tokens_details") or {}).get("reasoning_tokens", 0)
        txt = next((c["text"] for o in r.get("output", []) for c in (o.get("content") or [])
                    if c.get("type") == "output_text"), None)
        for c in json.loads(txt)["claims"]:
            # The model sometimes echoes ids as "[HGC|2]"; strip the brackets so the label joins its claim.
            cid = f"{pair}|stream|{c['claim_id'].strip().strip('[]').strip()}"
            rows.append({"claim_id": cid, "pair": pair,
                         "section": claims.loc[cid, "section"] if cid in claims.index else "?",
                         **{k: c[k] for k in ["polarity", "support", "about_asked_condition", "explanation"]}})
    k = pd.DataFrame(rows)
    k.to_csv(d / "claims.tsv", sep="\t", index=False)
    via = {json.loads(f.read_text()).get("via", "standard") for f in (d / "raw").glob("*.json")}
    L = [f"# L3 LLM claim check — {d.name} ({datetime.now():%Y-%m-%d})\n",
         f"Model `{MODEL}`, reasoning {REASONING}, API: {', '.join(sorted(via))}.\n",
         "## Exact counts\n",
         f"- pairs (streaming outputs) = API calls with a response: **{tot['calls']}**",
         f"- input tokens {tot['input']:,} (cached {tot['cached']:,}); output tokens {tot['output']:,} "
         f"(reasoning {tot['reasoning']:,})",
         f"- per call: {tot['input'] / max(tot['calls'], 1):,.0f} input, {tot['output'] / max(tot['calls'], 1):,.0f} output",
         f"- claims labelled: {len(k):,}\n",
         "## Support by polarity\n", pd.crosstab(k.polarity, k.support, margins=True).to_markdown(), "",
         "## HGC claims, by polarity\n",
         pd.crosstab(k[(k.section == "HGC")].polarity, k[(k.section == "HGC")].support, margins=True).to_markdown()]
    (d / "SUMMARY.md").write_text("\n".join(L))
    json.dump(tot | {"model": MODEL}, open(d / "usage_totals.json", "w"), indent=1)
    print("\n".join(L))


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("cmd", choices=["sample", "build", "count", "compile"])
    ap.add_argument("dir")
    ap.add_argument("--n", type=int, default=100)
    ap.add_argument("--all", action="store_true")
    a = ap.parse_args()
    d = Path(a.dir).resolve()
    {"sample": lambda: cmd_sample(d, a.n), "build": lambda: cmd_build(d, a.all),
     "count": lambda: cmd_count(d), "compile": lambda: cmd_compile(d)}[a.cmd]()
