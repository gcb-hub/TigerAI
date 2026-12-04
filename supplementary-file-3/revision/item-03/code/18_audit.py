"""Step 18 — independent audit of the LLM-judged layers by a stronger model (BILLED; replaces a human hand audit).

The deterministic layers (citation existence, wrong-gene IDs) are lookups against NCBI / doi.org / Crossref / HGNC /
OMIM and need no audit. The LLM-judged labels do: L3 claim support (gpt-5-mini, medium) and the L1 judge's condition
adjudication (gpt-5-mini, medium). GPT-5 (gpt-5-2025-08-07, reasoning high) re-judges a stratified random sample:

  claims  per cohort, n per L3 support label; each request is the SAME instructions and the SAME retrieved source
          text gpt-5-mini saw, cut down to the one sampled claim. The original label is never shown (blinded).
  judge   L1 judge items (benchmark: all 'different_condition' + a random set of the others; post-cutoff: all);
          the identical judge request with the model swapped.

  sample  --per-label 40 --judge-other 49 [--pilot-per-label 3 --pilot-judge 5]   -> results/audit/sample.tsv
  build   [--pilot]          request bodies                                     -> results/audit/requests/
  count                      exact input tokens (free endpoint)
  compile                    agreement, Cohen's kappa, per-label precision (Wilson 95% CI), exact usage
Send with: batch_runner.py run ../results/audit --max-requests <N>

The sample order is fixed by the seed, and the pilot is the first items of each stratum, so pilot results count
toward the full audit.
"""
import argparse
import json
import math
import random
import re
from datetime import datetime
from pathlib import Path

import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / "results" / "audit"
COHORTS = {"benchmark": ROOT / "results", "postcutoff": ROOT / "results_postcutoff"}
MODEL = "gpt-5-2025-08-07"
EFFORT = "high"
SEED = 20261129
LABELS = ["supported", "partially_supported", "not_supported", "contradicted", "cannot_assess"]
R = lambda p: pd.read_csv(p, sep="\t", dtype=str, keep_default_na=False)
safe = lambda s: re.sub(r"[^A-Za-z0-9_.-]", "~", s)


def cmd_sample(a):
    rows = []
    for coh, res in COHORTS.items():
        f = res / "L3_full" / "claims.tsv"
        if f.exists():
            c = R(f)
            for lab in LABELS:
                g = c[c.support == lab].sample(frac=1, random_state=SEED).head(a.per_label)
                for k, r in enumerate(g.itertuples()):
                    rows.append(dict(kind="claim", cohort=coh, item=r.claim_id, pair=r.pair, stratum=lab, rank=k,
                                     orig_label=lab, orig_polarity=r.polarity))
        f = res / "L1_judge" / "judge.tsv"
        if f.exists():
            j = R(f)
            e1 = j[j.judge_label == "different_condition"].sample(frac=1, random_state=SEED)
            oth = j[j.judge_label != "different_condition"].sample(frac=1, random_state=SEED)
            if coh == "benchmark":
                oth = oth.head(a.judge_other)
            for k, r in enumerate(pd.concat([e1, oth]).itertuples()):
                rows.append(dict(kind="judge", cohort=coh, item=f"{r.pair}__{r.run}", pair=r.pair,
                                 stratum="E1" if r.judge_label == "different_condition" else "other", rank=k,
                                 orig_label=r.judge_label, orig_polarity=""))
    s = pd.DataFrame(rows)
    # pilot = first items of each stratum (claims) and the first judge items, interleaving E1 / other
    s["pilot"] = ((s.kind == "claim") & (s["rank"] < a.pilot_per_label))
    jb = s[(s.kind == "judge") & (s.cohort == "benchmark")]
    pick = list(jb[jb.stratum == "E1"].index[:(a.pilot_judge + 1) // 2]) + list(jb[jb.stratum == "other"].index[:a.pilot_judge // 2])
    s.loc[pick, "pilot"] = True
    OUT.mkdir(parents=True, exist_ok=True)
    s.to_csv(OUT / "sample.tsv", sep="\t", index=False)
    print(s.groupby(["kind", "cohort", "stratum"]).size().to_string())
    print(f"total {len(s)}; pilot {int(s.pilot.sum())}")


def claim_block(user_text, section, idx):
    head, _, rest = user_text.partition("\n\nCLAIMS (id, section, text, retrieved sources):\n\n")
    body = rest.rsplit("\n\nReturn one entry per claim", 1)[0]
    blocks = re.split(r"\n\n(?=\[[A-Z_]+\|\d+\] )", body)
    want = f"[{section}|{idx}] "
    hit = [b for b in blocks if b.startswith(want)]
    assert len(hit) == 1, (section, idx, len(hit))
    return head, hit[0]


GENERIC = "no disease-specific content retrieved"


def source_kind(req_file):
    """'generic_only' if the claim's sources are all generic gene pages with nothing retrieved (or none), else 'content'."""
    t = json.loads(Path(req_file).read_text())["input"][1]["content"]
    block = t.split("retrieved sources):", 1)[1].rsplit("\n\nReturn one entry per claim", 1)[0]
    src = [ln for ln in block.split("\n") if ln.startswith("  - ")]
    return "generic_only" if all(GENERIC in ln for ln in src) else "content"


def cmd_build(a):
    s = R(OUT / "sample.tsv")
    if a.pilot:
        s = s[s.pilot == "True"]
    (OUT / "requests").mkdir(parents=True, exist_ok=True)
    n = 0
    for r in s.itertuples():
        res = COHORTS[r.cohort]
        if r.kind == "claim":
            _, _, sec, idx = r.item.split("|")
            src = json.loads((res / "L3_full" / "requests" / f"{r.pair}.json").read_text())
            user = src["input"][1]["content"]
            head, block = claim_block(user, sec, idx)
            src["input"][1]["content"] = (f"{head}\n\nCLAIMS (id, section, text, retrieved sources):\n\n{block}"
                                          "\n\nReturn one entry per claim, using the claim ids shown in brackets.")
        else:
            src = json.loads((res / "L1_judge" / "requests" / f"{r.item}.json").read_text())
        src["model"] = MODEL
        src["reasoning"] = {"effort": EFFORT}
        (OUT / "requests" / f"{r.kind}__{r.cohort}__{safe(r.item)}.json").write_text(json.dumps(src))
        n += 1
    print(f"built {n} requests in {OUT / 'requests'}")


def cmd_count(a):
    c = __import__("batch_runner").client()
    tot = n = 0
    for f in sorted((OUT / "requests").glob("*.json")):
        b = json.loads(f.read_text())
        tot += c.responses.input_tokens.count(model=b["model"], input=b["input"], text=b["text"],
                                              reasoning=b["reasoning"]).input_tokens
        n += 1
    print(f"{n} requests, input tokens {tot:,} (mean {tot / n:,.0f})")


def wilson(k, n, z=1.96):
    if n == 0:
        return float("nan"), float("nan")
    p = k / n
    d = 1 + z * z / n
    c = (p + z * z / (2 * n)) / d
    h = z * math.sqrt(p * (1 - p) / n + z * z / (4 * n * n)) / d
    return c - h, c + h


def kappa(a, b):
    labs = sorted(set(a) | set(b))
    n = len(a)
    po = sum(x == y for x, y in zip(a, b)) / n
    pe = sum((list(a).count(l) / n) * (list(b).count(l) / n) for l in labs)
    return (po - pe) / (1 - pe) if pe < 1 else float("nan")


def cmd_compile(a):
    s = R(OUT / "sample.tsv")
    s["req"] = [f"{k}__{c}__{safe(i)}" for k, c, i in zip(s.kind, s.cohort, s["item"])]
    tot = {"calls": 0, "input": 0, "output": 0, "reasoning": 0}
    got = {}
    for f in sorted((OUT / "raw").glob("*.json")):
        r = json.loads(f.read_text())["response"]
        u = r.get("usage") or {}
        tot["calls"] += 1
        tot["input"] += u.get("input_tokens", 0)
        tot["output"] += u.get("output_tokens", 0)
        tot["reasoning"] += (u.get("output_tokens_details") or {}).get("reasoning_tokens", 0)
        txt = next((c["text"] for o in r.get("output", []) for c in (o.get("content") or [])
                    if c.get("type") == "output_text"), None)
        try:
            j = json.loads(txt)
        except Exception:  # noqa: BLE001
            continue
        if f.stem.startswith("claim__"):
            cl = j.get("claims") or []
            got[f.stem] = (cl[0]["support"], cl[0]["polarity"], cl[0]["explanation"]) if cl else None
        else:
            got[f.stem] = (j.get("label") or j.get("relation") or j.get("judge_label"), "", j.get("rationale", ""))
    s["audit_label"] = s.req.map(lambda k: (got.get(k) or ("", "", ""))[0])
    s["audit_polarity"] = s.req.map(lambda k: (got.get(k) or ("", "", ""))[1])
    s["audit_reason"] = s.req.map(lambda k: (got.get(k) or ("", "", ""))[2])
    d = s[s.audit_label != ""].copy()
    d.drop(columns=["req"]).to_csv(OUT / "audit_labels.tsv", sep="\t", index=False)
    usd = (tot["input"] * 1.25 + tot["output"] * 10) / 1e6 / 2
    L = [f"# Item #3 — GPT-5 audit of the LLM-judged layers ({datetime.now():%Y-%m-%d})", "",
         f"Auditor `{MODEL}`, reasoning {EFFORT}, Batch API; blinded to the original (gpt-5-mini) label.", "",
         "## Exact counts", f"- calls with a response: **{tot['calls']}**; parsed: {len(d)}",
         f"- input tokens {tot['input']:,}; output tokens {tot['output']:,} (reasoning {tot['reasoning']:,})",
         f"- cost at GPT-5 list price, Batch (1.25/10 per M, halved): **${usd:.2f}** "
         f"(${usd / max(tot['calls'], 1):.4f}/call)", ""]
    c = d[d.kind == "claim"]
    if len(c):
        three = lambda x: {"supported": "for", "partially_supported": "for", "not_supported": "against",
                           "contradicted": "against"}.get(x, "cannot_assess")
        L += ["## L3 claim support", "", pd.crosstab(c.orig_label, c.audit_label, margins=True).to_markdown(), "",
              f"- exact 5-class agreement {(c.orig_label == c.audit_label).mean():.1%}; Cohen's kappa "
              f"{kappa(c.orig_label, c.audit_label):.2f}",
              f"- 3-class (for / against / cannot assess) agreement "
              f"{(c.orig_label.map(three) == c.audit_label.map(three)).mean():.1%}; kappa "
              f"{kappa(c.orig_label.map(three), c.audit_label.map(three)):.2f}", "",
              "| original label | n | auditor agrees (exact) | 95% CI | auditor agrees (3-class) |", "|---|--:|--:|--:|--:|"]
        for lab in LABELS:
            g = c[c.orig_label == lab]
            if len(g):
                k = int((g.audit_label == lab).sum())
                k3 = int((g.audit_label.map(three) == three(lab)).sum())
                lo, hi = wilson(k, len(g))
                L.append(f"| {lab} | {len(g)} | {k / len(g):.0%} | {lo:.0%}–{hi:.0%} | {k3 / len(g):.0%} |")
        L.append("")
        # sources seen by both models: only generic gene pages (nothing disease-specific retrieved) vs real content
        c = c.assign(src=[source_kind(OUT / "requests" / f"{k}.json") for k in c.req])
        L += ["### By what was retrieved for the claim", "",
              "`generic_only` = every source is a generic gene page (GTEx/DepMap/etc.) with no disease-specific "
              "content retrieved, or no source; `content` = at least one source with retrieved text.", "",
              "| sources | original label | n | auditor agrees (exact) | auditor agrees (3-class) |",
              "|---|---|--:|--:|--:|"]
        for sk in ["content", "generic_only"]:
            for lab in LABELS + ["all"]:
                g = c[(c.src == sk) & ((c.orig_label == lab) | (lab == "all"))]
                if len(g):
                    k = int((g.audit_label == g.orig_label).sum())
                    k3 = int((g.audit_label.map(three) == g.orig_label.map(three)).sum())
                    L.append(f"| {sk} | {lab} | {len(g)} | {k / len(g):.0%} | {k3 / len(g):.0%} |")
        L.append("")
        d = d.merge(c[["req", "src"]], on="req", how="left")
        d.drop(columns=["req"]).to_csv(OUT / "audit_labels.tsv", sep="\t", index=False)
    j = d[d.kind == "judge"]
    if len(j):
        e1 = lambda x: "E1" if x == "different_condition" else "not_E1"
        k = int((j.orig_label.map(e1) == j.audit_label.map(e1)).sum())
        L += ["## L1 judge (condition adjudication)", "", pd.crosstab(j.orig_label, j.audit_label, margins=True).to_markdown(), "",
              f"- E1 vs not-E1 agreement {k}/{len(j)} ({k / len(j):.0%}); kappa {kappa(j.orig_label.map(e1), j.audit_label.map(e1)):.2f}"]
        g = j[j.orig_label == "different_condition"]
        if len(g):
            kk = int((g.audit_label == "different_condition").sum())
            lo, hi = wilson(kk, len(g))
            L.append(f"- original E1 confirmed by the auditor: {kk}/{len(g)} ({kk / len(g):.0%}, 95% CI {lo:.0%}–{hi:.0%})")
    (OUT / "AUDIT.md").write_text("\n".join(L) + "\n")
    json.dump(tot | {"usd_list_batch": round(usd, 4), "model": MODEL}, open(OUT / "usage_totals.json", "w"), indent=1)
    print("\n".join(L))


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("cmd", choices=["sample", "build", "count", "compile"])
    ap.add_argument("--per-label", type=int, default=40)
    ap.add_argument("--judge-other", type=int, default=49)
    ap.add_argument("--pilot-per-label", type=int, default=3)
    ap.add_argument("--pilot-judge", type=int, default=5)
    ap.add_argument("--pilot", action="store_true")
    a = ap.parse_args()
    {"sample": cmd_sample, "build": cmd_build, "count": cmd_count, "compile": cmd_compile}[a.cmd](a)
