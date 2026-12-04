"""
Item #5 -- pilot summary: validity, tokens, cost extrapolation, and request-equivalence check.

  * Control pairs already have a streaming result from the manuscript prompt. Their batch input_tokens must equal the
    original input_tokens exactly -> the captured request reproduces the manuscript prompt.
  * Cost: tokens measured here; dollars via the item #6 calibration ($2.45 billed per 250,739
    standard-API tokens, input at 1/8 of output, Batch = 1/2) unless --billed-usd is given (then
    the extrapolation uses the pilot's own bill).
Writes results/pilot/summary.md and summary.json.
"""
import argparse
import json
from pathlib import Path

import pandas as pd

ITEM = Path(__file__).resolve().parents[1]
USD_PER_UNIT_BATCH = 2.45 / (241948 + 8791 / 8) / 2
N_FULL = 3407


def usage(p):
    j = json.loads(Path(p).read_text())
    r = j["response"]
    u = r["usage"]
    txt = "".join(c.get("text", "") for o in r["output"] if o.get("type") == "message"
                  for c in o.get("content", []) if c.get("type") == "output_text")
    return dict(input_tokens=u["input_tokens"], output_tokens=u["output_tokens"],
                reasoning_tokens=u.get("output_tokens_details", {}).get("reasoning_tokens"),
                verdict=json.loads(txt)["verdict"], model=r.get("model"))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--billed-usd", type=float, default=None)
    a = ap.parse_args()
    out = ITEM / "results" / "pilot_V21_discarded"   # the only pilot run so far
    p = pd.read_csv(ITEM / "data" / "pilot.tsv", sep="\t", keep_default_na=False)
    rows = []
    for _, r in p.iterrows():
        f = out / "raw" / r.raw_name
        rec = dict(uid=r.uid, role=r.pilot_role, phase=r["Highest Status Reached"], ok=f.exists())
        if f.exists():
            rec.update(usage(f))
        if r.existing_result:
            o = usage(r.existing_result)
            rec.update(orig_input_tokens=o["input_tokens"], orig_output_tokens=o["output_tokens"], orig_verdict=o["verdict"])
        rows.append(rec)
    d = pd.DataFrame(rows)
    new = d[(d.role == "new") & d.ok]
    ctl = d[d.role == "control"]
    tok_in, tok_out = d.loc[d.ok, "input_tokens"].sum(), d.loc[d.ok, "output_tokens"].sum()
    units_new = (new.input_tokens / 8 + new.output_tokens).mean()
    est_q = units_new * USD_PER_UNIT_BATCH
    state = json.loads((out / "batch_state.json").read_text())
    s = {
        "valid": f"{int(d.ok.sum())}/{len(d)}",
        "models": d.model.value_counts().to_dict() if "model" in d else {},
        "new_pairs_mean_input_tokens": round(new.input_tokens.mean(), 1),
        "new_pairs_mean_output_tokens": round(new.output_tokens.mean(), 1),
        "new_pairs_mean_reasoning_tokens": round(new.reasoning_tokens.mean(), 1),
        "pilot_total_tokens": {"input": int(tok_in), "output": int(tok_out)},
        "est_usd_pilot_calibrated": round(state.get("spent_usd", 0), 2),
        "est_usd_per_query_batch_calibrated": round(est_q, 4),
        "est_usd_full_3407_calibrated": round(est_q * N_FULL, 0),
        "controls": ctl[["uid", "input_tokens", "orig_input_tokens", "output_tokens", "orig_output_tokens",
                         "verdict", "orig_verdict"]].to_dict("records"),
        "controls_input_tokens_identical": bool((ctl.input_tokens == ctl.orig_input_tokens).all()),
        "verdicts_new": new.verdict.value_counts().to_dict(),
    }
    if a.billed_usd is not None:
        units_all = (d.loc[d.ok, "input_tokens"] / 8 + d.loc[d.ok, "output_tokens"]).sum()
        s["billed_usd_pilot"] = a.billed_usd
        s["est_usd_full_3407_from_bill"] = round(a.billed_usd / units_all * units_new * N_FULL, 0)
    (out / "summary.json").write_text(json.dumps(s, indent=2, default=str))
    md = ["# Item #5 pilot summary", ""] + [f"- **{k}**: {v}" for k, v in s.items()]
    (out / "summary.md").write_text("\n".join(md) + "\n")
    print("\n".join(md))


if __name__ == "__main__":
    main()
