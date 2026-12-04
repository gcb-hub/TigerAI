"""
Compile simple-prompt results: answers, token usage, latency, cost extrapolation
to 13,022 pairs, and agreement with the primary GPT-5 (ICES rubric) run.

Outputs (in --out):
  compiled.tsv   one row per pair (simple answer, pooled verdict, tokens, latency)
  summary.md     human-readable summary (cost + agreement)
  summary.json   machine-readable numbers

Cost model: NO hard-coded prices (GPT-5 pricing has changed since the primary run).
Extrapolation is done in tokens, then converted to dollars using the amount
actually billed for the spot check (--billed-usd, from the OpenAI dashboard):
    est_13k = billed_usd * (weighted mean cost-units / sample mean cost-units) * 13022 / n
where cost-units = uncached_in*r_in + cached_in*r_cached + output_tokens (output incl.
reasoning). The relative weights r_in, r_cached only matter marginally because input is
~85 tokens/call; defaults follow OpenAI's usual 1:8 and 1:80 output ratios.

Usage (from repo root):
  revision/item-06/.venv/bin/python revision/item-06/code/03_compile.py \
      --sample revision/item-06/data/spotcheck_100.tsv \
      --out revision/item-06/results/spotcheck_100 [--billed-usd X.XX]
"""
import argparse
import json
import sys
from pathlib import Path

import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parent))
from simple_prompt import LEVEL_RANK, MODEL, OPTIONS, SUPPORTED_LEVELS  # noqa: E402

N_TOTAL = 13022

ap = argparse.ArgumentParser()
ap.add_argument("--sample", required=True)
ap.add_argument("--out", required=True)
ap.add_argument("--pooled-raw", default="result/pooled", help="primary-run raw JSONs (for token comparison)")
ap.add_argument("--r-in", type=float, default=1/8, help="input-token price relative to output")
ap.add_argument("--r-cached", type=float, default=1/80, help="cached-input price relative to output")
ap.add_argument("--billed-usd", type=float, default=None, help="actual spend for this spot check (dashboard)")
args = ap.parse_args()

out = Path(args.out)
sample = pd.read_csv(args.sample, sep="\t")


def usage_of(resp):
    u = resp.get("usage") or {}
    return dict(
        in_tok=u.get("input_tokens", 0),
        cached_tok=(u.get("input_tokens_details") or {}).get("cached_tokens", 0),
        out_tok=u.get("output_tokens", 0),
        reason_tok=(u.get("output_tokens_details") or {}).get("reasoning_tokens", 0),
    )


def cost_of(u):  # output-token-equivalent cost units (price-free)
    return (u["in_tok"] - u["cached_tok"]) * args.r_in + u["cached_tok"] * args.r_cached + u["out_tok"]


rows = []
for _, s in sample.iterrows():
    f = out / "raw" / f"{s['gene']}-{s['indication_mesh_id']}.json"
    r = dict(uid=s["uid"], gene=s["gene"], indication=s["indication_mesh_term"], mesh=s["indication_mesh_id"],
             pooled_verdict=s["pooled_verdict"], pooled_ICES=s["pooled_ICES"], stratum_N=s["stratum_N"])
    if f.exists():
        d = json.loads(f.read_text())
        resp = d["response"]
        r["status"] = resp.get("status")
        r["model"] = resp.get("model")
        r["latency_sec"] = d["metadata"]["latency_sec"]
        txt = "".join(c.get("text", "") for o in resp.get("output", []) if o.get("type") == "message"
                      for c in o.get("content", []) if c.get("type") == "output_text")
        try:
            r["simple_answer"] = json.loads(txt)["answer"]
        except Exception:  # noqa: BLE001
            r["simple_answer"] = None
        r.update(usage_of(resp))
        r["cost_units"] = cost_of(r)
    else:
        r["status"] = "missing"
    # primary-run usage for the same pair
    pf = Path(args.pooled_raw) / f"{s['gene']}-{s['indication_mesh_id']}.json"
    if pf.exists():
        pu = usage_of(json.loads(pf.read_text())["response"])
        r["primary_in_tok"], r["primary_out_tok"], r["primary_reason_tok"] = pu["in_tok"], pu["out_tok"], pu["reason_tok"]
        r["primary_cost_units"] = cost_of(pu)
    rows.append(r)

df = pd.DataFrame(rows)
df.to_csv(out / "compiled.tsv", sep="\t", index=False)
ok = df[df["simple_answer"].notna()] if "simple_answer" in df else df.iloc[0:0]

# ---------- cost ----------
w = df.groupby("pooled_verdict")["stratum_N"].first() / N_TOTAL  # population weights
strat = ok.groupby("pooled_verdict").agg(
    n=("uid", "size"), in_tok=("in_tok", "mean"), out_tok=("out_tok", "mean"), reason_tok=("reason_tok", "mean"),
    cost_units=("cost_units", "mean"), latency=("latency_sec", "mean"),
    primary_cost_units=("primary_cost_units", "mean"), primary_out_tok=("primary_out_tok", "mean"))
strat["weight"] = w
wavg = lambda col: float((strat[col] * strat["weight"]).sum() / strat["weight"].sum())  # noqa: E731

S = dict(
    model=MODEL, n_sampled=len(df), n_ok=len(ok),
    n_failed=int(len(df) - len(ok)),
    models_returned=sorted(ok["model"].dropna().unique().tolist()),
    sample_total_tokens=dict(input=int(ok.in_tok.sum()), output_incl_reasoning=int(ok.out_tok.sum()),
                             reasoning=int(ok.reason_tok.sum())),
    mean_output_tokens_unweighted=round(float(ok.out_tok.mean())),
    mean_output_tokens_weighted=round(wavg("out_tok")),
    mean_reasoning_tokens_weighted=round(wavg("reason_tok")),
    mean_latency_sec_weighted=round(wavg("latency"), 1),
)
# population re-weighting factor: how much a random 13k pair costs relative to a pair in this stratified sample
S["weighting_factor"] = round(wavg("cost_units") / float(ok.cost_units.mean()), 4)
S["est_13k_output_tokens_M"] = round(wavg("out_tok") * N_TOTAL / 1e6, 2)
S["est_13k_input_tokens_M"] = round(wavg("in_tok") * N_TOTAL / 1e6, 3)
if strat["primary_cost_units"].notna().all():
    S["primary_mean_output_tokens_weighted"] = round(wavg("primary_out_tok") if "primary_out_tok" in strat else float("nan"))
    S["token_cost_ratio_simple_vs_primary"] = round(wavg("cost_units") / wavg("primary_cost_units"), 4)
if args.billed_usd is not None:
    per_q = args.billed_usd / len(ok) * S["weighting_factor"]
    S["billed_usd"] = args.billed_usd
    S["per_query_usd_weighted"] = round(per_q, 5)
    S["est_13k_streaming_usd"] = round(per_q * N_TOTAL, 2)
    S["est_13k_batch_usd"] = round(per_q * N_TOTAL / 2, 2)

# ---------- agreement with primary run ----------
ct = pd.crosstab(ok["pooled_verdict"], ok["simple_answer"]).reindex(index=OPTIONS, columns=OPTIONS, fill_value=0)
ok = ok.assign(simple_sup=ok.simple_answer.isin(SUPPORTED_LEVELS), pooled_sup=ok.pooled_verdict.isin(SUPPORTED_LEVELS))
bin_ct = pd.crosstab(ok.pooled_sup, ok.simple_sup).reindex(index=[True, False], columns=[True, False], fill_value=0)
exact = float((ok.simple_answer == ok.pooled_verdict).mean())
binary = float((ok.simple_sup == ok.pooled_sup).mean())
shift = (ok.simple_answer.map(LEVEL_RANK) - ok.pooled_verdict.map(LEVEL_RANK))
S.update(exact_agreement_unweighted=round(exact, 3), binary_agreement_unweighted=round(binary, 3),
         mean_level_shift_simple_minus_primary=round(float(shift.mean()), 2),
         simple_answer_distribution=ok.simple_answer.value_counts().reindex(OPTIONS, fill_value=0).to_dict())
# population-weighted estimate of the simple-prompt supported rate (vs 1121/13022 = 8.6% primary)
sup_by_stratum = ok.groupby("pooled_verdict").simple_sup.mean()
S["est_simple_supported_rate_weighted"] = round(float((sup_by_stratum * w).sum()), 3)
S["primary_supported_rate"] = round(1121 / N_TOTAL, 3)

(out / "summary.json").write_text(json.dumps(S, indent=2, default=str))

md = [f"# Item #6 spot check — simple one-sentence prompt ({MODEL})\n",
      f"- Pairs: {S['n_ok']}/{S['n_sampled']} completed (failures: {S['n_failed']}); models returned: {S['models_returned']}",
      f"- Tokens (sample total): {S['sample_total_tokens']}",
      f"- Mean output tokens/query (incl. reasoning): {S['mean_output_tokens_unweighted']} in sample, "
      f"{S['mean_output_tokens_weighted']} population-weighted (weighting factor {S['weighting_factor']}); "
      f"mean latency {S['mean_latency_sec_weighted']} s",
      f"- Extrapolated 13,022 pairs: {S['est_13k_output_tokens_M']} M output tokens + {S['est_13k_input_tokens_M']} M input tokens",
      ]
if "token_cost_ratio_simple_vs_primary" in S:
    md.append(f"- Same 100 pairs under the primary ICES prompt: {S['primary_mean_output_tokens_weighted']} output tokens/query (weighted); "
              f"simple prompt costs **{S['token_cost_ratio_simple_vs_primary']:.1%}** of the primary run in token-cost terms")
if args.billed_usd is not None:
    md.append(f"- Billed for spot check: ${args.billed_usd} → ${S['per_query_usd_weighted']}/query (weighted) → "
              f"**13k estimate: ${S['est_13k_streaming_usd']} (standard API) / ~${S['est_13k_batch_usd']} (Batch API, 50% off)**")
else:
    md.append("- Dollar estimate pending: re-run with --billed-usd <amount billed for this spot check>")
md += ["\n## Per-stratum (by primary-run verdict)\n", strat.round(4).to_markdown(),
       "\n## Agreement with primary ICES run (stratified sample — unweighted, descriptive only)\n",
       f"- Exact 5-level agreement: {exact:.1%}; binary (Strong/Very Strong) agreement: {binary:.1%}",
       f"- Mean level shift (simple − primary): {S['mean_level_shift_simple_minus_primary']:+.2f}",
       f"- Population-weighted simple-prompt supported rate: {S['est_simple_supported_rate_weighted']:.1%} "
       f"(primary: {S['primary_supported_rate']:.1%})",
       "\nRows = primary verdict, columns = simple-prompt answer:\n", ct.to_markdown(),
       "\nBinary (supported = Strong/Very Strong); rows = primary, columns = simple:\n", bin_ct.to_markdown()]
(out / "summary.md").write_text("\n".join(md) + "\n")
print("\n".join(md))
