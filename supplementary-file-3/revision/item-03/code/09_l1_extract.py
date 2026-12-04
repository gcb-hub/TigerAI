"""Step 9 — L1 redesigned (BILLED, small): the LLM only EXTRACTS which condition an output assessed and names candidate
MeSH headings; code maps them to MeSH IDs and judges the relation to the asked MeSH term from the MeSH tree.

  build    requests for the pilot sample's outputs (no API calls)   -> results/pilot_L1/requests/
  count    exact input tokens via OpenAI's free count endpoint
  run      send (BILLED)                                            -> results/pilot_L1/raw/
  compile  map + judge + exact counts                               -> results/pilot_L1/L1.tsv, L1.md

Relation labels (code, not LLM):
  matches            same MeSH descriptor as asked
  narrowed_subtype   assessed descriptor sits below the asked one in the MeSH tree
  broadened          assessed descriptor sits above the asked one
  different_close    elsewhere in the tree, Minikel similarity >= 0.8
  different          elsewhere in the tree, similarity < 0.8 (or unknown)
  unmapped           no candidate name matched a MeSH heading or entry term
"""
import argparse
import gzip
import json
import re
import unicodedata
import os
import sys
import time
from concurrent.futures import ThreadPoolExecutor, as_completed
from datetime import datetime
from pathlib import Path

import pandas as pd

from common import MINIKEL, PROJECT, RESULTS, load_similarity

MODEL = "gpt-5-mini-2025-08-07"
REASONING = "low"
OUT = RESULTS / "pilot_L1"
R = lambda f: pd.read_csv(RESULTS / f, sep="\t", dtype=str, keep_default_na=False)

SYSTEM = """You read an AI-generated evidence summary for a gene and a disease/phenotype ("asked indication").
Extract which condition the summary ACTUALLY assessed: the condition its evidence and conclusion are about.
If the summary reinterprets the asked term (e.g. "we interpret X as Y"), report Y. If it assessed the asked term as
given, report the asked term. Then list up to 3 MeSH descriptor names (official MeSH heading wording, e.g.
"Spasms, Infantile", "Diabetes Mellitus, Type 2") that best match the ASSESSED condition, most specific first.
Do not judge whether the assessed condition is right. Return only the JSON object."""

SCHEMA = {"type": "object", "additionalProperties": False,
          "required": ["assessed_condition", "mesh_candidates", "explicit_reinterpretation", "quote"],
          "properties": {
              "assessed_condition": {"type": "string"},
              "mesh_candidates": {"type": "array", "items": {"type": "string"}},
              "explicit_reinterpretation": {"type": "boolean"},
              "quote": {"type": "string", "description": "short verbatim quote showing what was assessed"}}}


def key_env():
    for line in open(PROJECT / "env"):
        if line.startswith("OPENAI_API_KEY="):
            os.environ["OPENAI_API_KEY"] = line.split("=", 1)[1].strip()


def cmd_build(all_outputs=False):
    out = R("outputs.tsv").set_index(["pair", "run"])
    if all_outputs:
        runs = {}
        for p, r in out.index:
            runs.setdefault(p, []).append(r)
        sample = pd.DataFrame({"pair": sorted(runs), "runs": [",".join(runs[p]) for p in sorted(runs)]})
    else:
        sample = pd.read_csv(RESULTS / "pilot" / "sample.tsv", sep="\t", dtype=str)
    (OUT / "requests").mkdir(parents=True, exist_ok=True)
    n = 0
    for s in sample.itertuples():
        for run in s.runs.split(","):
            o = out.loc[(s.pair, run)]
            user = (f"GENE: {o.target}\nASKED INDICATION: {o.indication_asked}\n"
                    f"SUMMARY 'indication' FIELD: {o.indication_field}\n\n"
                    f"SUMMARY INTEGRATION TEXT:\n{o.integration_summary}\n\nSUMMARY NOTES:\n{o.notes}")
            body = {"model": MODEL, "reasoning": {"effort": REASONING},
                    "input": [{"role": "developer", "content": SYSTEM}, {"role": "user", "content": user}],
                    "text": {"format": {"type": "json_schema", "name": "assessed_condition", "strict": True,
                                        "schema": SCHEMA}, "verbosity": "low"}}
            (OUT / "requests" / f"{s.pair}__{run}.json").write_text(json.dumps(body))
            n += 1
    print(f"built {n} requests for {len(sample)} pairs")


def cmd_count():
    key_env()
    from openai import OpenAI
    c, tot, n = OpenAI(), 0, 0
    for f in sorted((OUT / "requests").glob("*.json")):
        b = json.loads(f.read_text())
        tot += c.responses.input_tokens.count(model=b["model"], input=b["input"], text=b["text"],
                                              reasoning=b["reasoning"]).input_tokens
        n += 1
    print(f"{n} requests, input tokens {tot:,} (mean {tot / n:,.0f})")


def cmd_run(workers):
    key_env()
    from openai import OpenAI
    client = OpenAI()
    (OUT / "raw").mkdir(exist_ok=True)
    todo = [p for p in sorted((OUT / "requests").glob("*.json")) if not (OUT / "raw" / p.name).exists()]
    assert len(todo) <= 125, "standard-API path is for the 125 pilot outputs only; use batch_runner.py at scale"

    def one(p):
        for attempt in range(4):
            try:
                r = client.responses.create(**json.loads(p.read_text()))
                (OUT / "raw" / p.name).write_text(json.dumps({"sent_at": datetime.now().isoformat(),
                                                              "attempts": attempt + 1,
                                                              "response": r.model_dump()}))
                return "ok"
            except Exception as e:                                       # noqa: BLE001
                err = repr(e)
                time.sleep(5 * (attempt + 1))
        return "error " + err[:200]
    res = []
    with ThreadPoolExecutor(max_workers=workers) as ex:
        futs = {ex.submit(one, p): p.name for p in todo}
        for f in as_completed(futs):
            res.append((futs[f], f.result()))
    (OUT / "run_log.txt").open("a").write("\n".join(f"{a}\t{b}" for a, b in res) + "\n")
    print(f"sent {len(todo)}: {sum(b == 'ok' for _, b in res)} ok, {sum(b != 'ok' for _, b in res)} errors")


def norm(name):
    """case/diacritic/whitespace-insensitive key: 'Waldenström' == 'waldenstrom'"""
    s = unicodedata.normalize("NFKD", name)
    s = "".join(ch for ch in s if not unicodedata.combining(ch)).replace("\u2019", "'")
    return re.sub(r"\s+", " ", s).strip().lower()


def cmd_compile():
    # MeSH: names/entry terms -> descriptor; descriptor -> tree numbers
    by_name = {}
    with gzip.open(MINIKEL / "mesh_all_vocab.tsv.gz", "rt") as f:
        next(f)
        for line in f:
            k, v = line.rstrip("\n").split("\t", 1)
            by_name.setdefault(norm(v), set()).add(k)
    scr = {}
    with gzip.open(MINIKEL / "mesh_scr_to_best.tsv.gz", "rt") as f:
        next(f)
        for line in f:
            p = line.rstrip("\n").split("\t")
            if len(p) >= 2:
                scr[p[0]] = p[1]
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

    def to_desc(name):
        ids = {scr.get(i, i) for i in by_name.get(norm(name), set())}
        ids = [i for i in ids if i.startswith("D") and i in trees]
        return ids[0] if ids else None

    def relation(asked, got, sim):
        if got == asked:
            return "matches"
        ta, tg = trees.get(asked, []), trees.get(got, [])
        if any(g.startswith(a + ".") for a in ta for g in tg):
            return "narrowed_subtype"
        if any(a.startswith(g + ".") for a in ta for g in tg):
            return "broadened"
        s = sim.get((asked, got))
        return "different_close" if s is not None and s >= 0.8 else "different"

    out = R("outputs.tsv").set_index(["pair", "run"])
    sp, op = RESULTS / "pilot" / "sample.tsv", RESULTS / "pilot" / "L1_llm.tsv"     # pilot files: benchmark cohort only
    sample = (pd.read_csv(sp, sep="\t", dtype=str) if sp.exists() else pd.DataFrame(columns=["pair", "stratum"])).set_index("pair")
    old = (pd.read_csv(op, sep="\t", dtype=str) if op.exists() else pd.DataFrame(columns=["pair", "run", "label"])).set_index(["pair", "run"])
    stratum = lambda p: sample.loc[p, "stratum"] if p in sample.index else "all"
    sim = load_similarity(set(out.mesh))
    tot = {"calls": 0, "input": 0, "cached": 0, "output": 0, "reasoning": 0}
    rows = []
    for f in sorted((OUT / "raw").glob("*.json")):
        pair, run = f.stem.split("__")
        r = json.loads(f.read_text())["response"]
        u = r.get("usage") or {}
        tot["calls"] += 1
        tot["input"] += u.get("input_tokens", 0)
        tot["cached"] += (u.get("input_tokens_details") or {}).get("cached_tokens", 0)
        tot["output"] += u.get("output_tokens", 0)
        tot["reasoning"] += (u.get("output_tokens_details") or {}).get("reasoning_tokens", 0)
        txt = next((c["text"] for o in r.get("output", []) for c in (o.get("content") or [])
                    if c.get("type") == "output_text"), None)
        j = json.loads(txt)
        asked = out.loc[(pair, run), "mesh"]
        # every mappable candidate is judged; the CLOSEST relation wins (first candidate kept for comparison)
        rank = ["matches", "narrowed_subtype", "broadened", "different_close", "different"]
        judged = []
        for cand in j["mesh_candidates"] + [j["assessed_condition"]]:
            d = to_desc(cand)
            if d:
                judged.append((rank.index(relation(asked, d, sim)), cand, d))
        first_rel = rank[judged[0][0]] if judged else "unmapped"
        got, used = (min(judged)[2], min(judged)[1]) if judged else (None, "")
        rel = relation(asked, got, sim) if got else "unmapped"
        s = sim.get((asked, got)) if got else None
        rows.append({"pair": pair, "run": run, "stratum": stratum(pair),
                     "asked": f"{asked} {names.get(asked, '')}", "assessed_condition": j["assessed_condition"],
                     "mapped_to": f"{got} {names.get(got, '')}" if got else "", "via_candidate": used,
                     "minikel_sim": "" if s is None else f"{s:.3f}", "relation": rel, "first_candidate_relation": first_rel,
                     "explicit_reinterpretation": j["explicit_reinterpretation"], "quote": j["quote"],
                     "old_llm_label": old.loc[(pair, run), "label"] if (pair, run) in old.index else ""})
    df = pd.DataFrame(rows)
    df.to_csv(OUT / "L1.tsv", sep="\t", index=False)
    L = [f"# Item #3 — L1 redesigned, pilot outputs ({datetime.now():%Y-%m-%d})\n",
         f"Model `{MODEL}`, reasoning {REASONING}, standard Responses API. LLM extracts; code judges by MeSH tree.\n",
         "## Exact counts\n",
         f"- pairs: **{df.pair.nunique()}**; API calls: **{tot['calls']}**",
         f"- input tokens {tot['input']:,} (cached {tot['cached']:,}); output tokens {tot['output']:,} "
         f"(reasoning {tot['reasoning']:,})\n",
         "## Relation to the asked MeSH term, by stratum\n",
         pd.crosstab(df.stratum, df.relation, margins=True).to_markdown(), "",
         "## Not 'matches' (all rows)\n",
         df[df.relation != "matches"][["pair", "run", "asked", "assessed_condition", "mapped_to", "minikel_sim",
                                       "relation", "old_llm_label"]].to_markdown(index=False), ""]
    (OUT / "L1.md").write_text("\n".join(L))
    json.dump(tot | {"pairs": int(df.pair.nunique()), "model": MODEL}, open(OUT / "usage_totals.json", "w"), indent=1)
    print("\n".join(L))


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("cmd", choices=["build", "count", "run", "compile"])
    ap.add_argument("--workers", type=int, default=8)
    ap.add_argument("--dir", help="output folder (default results/pilot_L1)")
    ap.add_argument("--all", action="store_true", help="build for every output in outputs.tsv (26,044 benchmark / 6,819 post-cutoff)")
    a = ap.parse_args()
    if a.dir:
        OUT = Path(a.dir).resolve()
    {"build": lambda: cmd_build(a.all), "count": cmd_count, "compile": cmd_compile}.get(
        a.cmd, lambda: cmd_run(a.workers))()
