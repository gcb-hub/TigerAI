"""Step 12 — L1 second stage (BILLED, small; approved 2026-11-19): an LLM judge for the outputs the MeSH-tree rule
flagged as 'different' / 'different_close'. The tree alone gives false alarms (MeSH files the same disease on
several axes: symptom vs disorder, organ vs histology), so the judge sees the official MeSH definition (scope note)
and tree positions of BOTH the asked term and the term the output was mapped to, plus what the output itself says.

  build    fetch MeSH scope notes (NCBI E-utilities, free, cached) + request bodies   -> results/L1_judge/requests/
  count    exact input tokens (free count endpoint)
  compile  labels + exact counts                                                     -> results/L1_judge/judge.tsv, JUDGE.md
Send with:  batch_runner.py run ../results/L1_judge --max-requests <N>

E1 (wrong condition) = judge label 'different_condition'.
"""
import argparse
import gzip
import json
from datetime import datetime

import pandas as pd

from common import MINIKEL, PROJECT, RESULTS, Http, load_env

MODEL = "gpt-5-mini-2025-08-07"
REASONING = "medium"
OUT = RESULTS / "L1_judge"
R = lambda p: pd.read_csv(p, sep="\t", dtype=str, keep_default_na=False)
EUTILS = "https://eutils.ncbi.nlm.nih.gov/entrez/eutils/"

SYSTEM = """You check whether an AI-generated evidence summary assessed the disease/phenotype it was ASKED about.
You get the ASKED MeSH term and the MeSH term that the condition the summary actually assessed was mapped to, each
with its official MeSH definition (scope note), entry terms and MeSH tree positions, plus the summary's own words.

Decide the relation of the ASSESSED condition to the ASKED term, using the MeSH definitions as the authority:
- same_condition: the same disease/phenotype, only named differently, or MeSH files it on another axis (e.g. a
  histological vs an organ-based heading for the same tumour, or a disorder vs its defining symptom when the
  definitions describe the same clinical entity).
- subtype_of_asked: a specific form, subtype or cause of the asked condition, so evidence about it is evidence
  about the asked condition.
- broader_than_asked: a broader category that contains the asked condition.
- different_condition: a different clinical entity than the asked term as MeSH defines it, so evidence about the
  assessed condition is NOT evidence about the asked condition (e.g. asked 'Spasm' = involuntary muscle
  contraction, assessed 'infantile spasms' = an epileptic encephalopathy).
- mapping_error: the mapped MeSH term does not describe what the summary assessed; judge from the summary's words
  if you can, otherwise use this label.
Also state, from the summary's words, whether it assessed the asked term as given or reinterpreted it.
Return only the JSON object."""

SCHEMA = {"type": "object", "additionalProperties": False,
          "required": ["label", "summary_reinterpreted", "assessed_in_own_words", "rationale"],
          "properties": {
              "label": {"type": "string", "enum": ["same_condition", "subtype_of_asked", "broader_than_asked",
                                                   "different_condition", "mapping_error"]},
              "summary_reinterpreted": {"type": "boolean"},
              "assessed_in_own_words": {"type": "string"},
              "rationale": {"type": "string", "description": "one or two sentences citing the definitions"}}}


def mesh_records(ids):
    """MeSH descriptor id -> {name, scope, entry_terms} from NCBI E-utilities (cached in the HTTP cache)."""
    key, h, out = load_env().get("NCBI_API_KEY"), Http({"eutils": 0.12}), {}
    for d in sorted(ids):
        st, b = h.fetch("eutils", f"mesh_esearch:{d}", EUTILS + "esearch.fcgi",
                        params={"db": "mesh", "term": f"{d}[MHUI]", "retmode": "json", "api_key": key})
        uids = json.loads(b)["esearchresult"]["idlist"] if st == 200 else []
        uid = next((u for u in uids if u.startswith("68") or len(uids) == 1), uids[0] if uids else None)
        if not uid:
            continue
        st, b = h.fetch("eutils", f"mesh_esummary:{uid}", EUTILS + "esummary.fcgi",
                        params={"db": "mesh", "id": uid, "retmode": "json", "api_key": key})
        r = json.loads(b)["result"][uid]
        if r.get("ds_meshui") != d:
            continue
        out[d] = {"scope": r.get("ds_scopenote", "").strip(), "entry": r.get("ds_meshterms", [])[:8]}
    return out


def mesh_tree():
    trees, names = {}, {}
    for line in open(MINIKEL / "mesh_tree.tsv"):
        p = line.split()
        if len(p) == 2:
            trees.setdefault(p[0], []).append(p[1])
    with gzip.open(MINIKEL / "mesh_best_names.tsv.gz", "rt") as f:
        next(f)
        for line in f:
            k, v = line.rstrip("\n").split("\t", 1)
            names[k] = v
    by_tree = {t: d for d, ts in trees.items() for t in ts}
    path = lambda t: " > ".join(names.get(by_tree.get(".".join(t.split(".")[:i + 1]), ""), "?")
                                for i in range(len(t.split("."))))
    return trees, names, path


def flagged():
    l1 = R(RESULTS / "L1_full" / "L1.tsv")
    return l1[l1.relation.isin(["different", "different_close"])].copy()


def cmd_build():
    f = flagged()
    f["asked_id"] = f.asked.str.split().str[0]
    f["got_id"] = f.mapped_to.str.split().str[0]
    recs = mesh_records(set(f.asked_id) | set(f.got_id))
    trees, names, path = mesh_tree()
    out = R(RESULTS / "outputs.tsv").set_index(["pair", "run"])

    def block(label, d):
        r = recs.get(d, {})
        tp = "\n".join(f"  {t}: {path(t)}" for t in trees.get(d, [])[:4])
        return (f"{label} MeSH term: {names.get(d, d)} ({d})\n  definition: {r.get('scope') or '(none)'}\n"
                f"  entry terms: {'; '.join(r.get('entry', []))}\n  tree positions:\n{tp}")

    (OUT / "requests").mkdir(parents=True, exist_ok=True)
    for r in f.itertuples():
        o = out.loc[(r.pair, r.run)]
        user = (f"GENE: {o.target}\n\n{block('ASKED', r.asked_id)}\n\n{block('ASSESSED (mapped)', r.got_id)}\n\n"
                f"SUMMARY 'indication' FIELD: {o.indication_field}\n"
                f"Condition the summary assessed (extracted): {r.assessed_condition}\n"
                f"Quote: {r.quote}\n\nSUMMARY INTEGRATION TEXT:\n{o.integration_summary}\n\nSUMMARY NOTES:\n{o.notes}")
        body = {"model": MODEL, "reasoning": {"effort": REASONING},
                "input": [{"role": "developer", "content": SYSTEM}, {"role": "user", "content": user}],
                "text": {"format": {"type": "json_schema", "name": "l1_judge", "strict": True, "schema": SCHEMA},
                         "verbosity": "low"}}
        (OUT / "requests" / f"{r.pair}__{r.run}.json").write_text(json.dumps(body))
    miss = sorted((set(f.asked_id) | set(f.got_id)) - set(recs))
    print(f"built {len(f)} requests ({f.pair.nunique()} pairs); MeSH definitions for {len(recs)} terms, "
          f"missing {len(miss)} {miss[:10]}")


def cmd_count():
    for line in open(PROJECT / "env"):
        if line.startswith("OPENAI_API_KEY="):
            import os
            os.environ["OPENAI_API_KEY"] = line.split("=", 1)[1].strip()
    from openai import OpenAI
    c, tot, n = OpenAI(), 0, 0
    for p in sorted((OUT / "requests").glob("*.json")):
        b = json.loads(p.read_text())
        tot += c.responses.input_tokens.count(model=b["model"], input=b["input"], text=b["text"],
                                              reasoning=b["reasoning"]).input_tokens
        n += 1
    print(f"{n} requests, input tokens {tot:,} (mean {tot / n:,.0f})")


def cmd_compile():
    f = flagged().set_index(["pair", "run"])
    tot = {"calls": 0, "input": 0, "cached": 0, "output": 0, "reasoning": 0}
    rows = []
    for p in sorted((OUT / "raw").glob("*.json")):
        pair, run = p.stem.split("__")
        r = json.loads(p.read_text())["response"]
        u = r.get("usage") or {}
        tot["calls"] += 1
        tot["input"] += u.get("input_tokens", 0)
        tot["cached"] += (u.get("input_tokens_details") or {}).get("cached_tokens", 0)
        tot["output"] += u.get("output_tokens", 0)
        tot["reasoning"] += (u.get("output_tokens_details") or {}).get("reasoning_tokens", 0)
        txt = next(c["text"] for o in r.get("output", []) for c in (o.get("content") or [])
                   if c.get("type") == "output_text")
        j = json.loads(txt)
        x = f.loc[(pair, run)]
        rows.append({"pair": pair, "run": run, "asked": x.asked, "mapped_to": x.mapped_to,
                     "tree_relation": x.relation, "assessed_condition": x.assessed_condition,
                     "judge_label": j["label"], "summary_reinterpreted": j["summary_reinterpreted"],
                     "assessed_in_own_words": j["assessed_in_own_words"], "rationale": j["rationale"]})
    df = pd.DataFrame(rows)
    df["E1"] = df.judge_label.eq("different_condition")
    df.to_csv(OUT / "judge.tsv", sep="\t", index=False)
    L = [f"# Item #3 — L1 judge on tree-flagged outputs ({datetime.now():%Y-%m-%d})\n",
         f"Model `{MODEL}`, reasoning {REASONING}. Input: MeSH definitions of asked + mapped term, summary text.\n",
         "## Exact counts\n",
         f"- outputs judged: **{tot['calls']}** ({df.pair.nunique()} pairs); API calls: **{tot['calls']}**",
         f"- input tokens {tot['input']:,} (cached {tot['cached']:,}); output tokens {tot['output']:,} "
         f"(reasoning {tot['reasoning']:,})\n",
         "## Judge label by tree relation\n", pd.crosstab(df.tree_relation, df.judge_label, margins=True).to_markdown(),
         "", "## different_condition (E1)\n",
         df[df.E1][["pair", "run", "asked", "mapped_to", "assessed_in_own_words", "rationale"]].to_markdown(index=False),
         ""]
    (OUT / "JUDGE.md").write_text("\n".join(L))
    json.dump(tot | {"pairs": int(df.pair.nunique()), "model": MODEL}, open(OUT / "usage_totals.json", "w"), indent=1)
    print("\n".join(L[:9]))


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("cmd", choices=["build", "count", "compile"])
    {"build": cmd_build, "count": cmd_count, "compile": cmd_compile}[ap.parse_args().cmd]()
