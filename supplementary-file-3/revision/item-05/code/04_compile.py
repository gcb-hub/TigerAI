"""
Item #5 -- compile GPT-5 ICES results + clinical outcomes + human support for the post-cutoff pairs.

GPT-5 result per pair, first found of:
  1. existing_result  (result/citeline-latest-01222026/, streaming, manuscript prompt query_pooled.py, Dec 2025 - Jan 2026)
  2. results/full/raw/<GENE>-<MESH>.json   (this item, Batch API, same prompt)

Clinical coding (Minikel et al. succ_* convention, derived from pp_13k: launched = success at every
transition; active at phase X = success up to X, unresolved after; historical at X = failure at X->next):
  phase_main : Phase I/II -> II, Phase II/III -> III; Launched / Registered / Pre-registration -> Launched
  phase_low  : sensitivity, Phase I/II -> I, Phase II/III -> II
  phase_prereg3 : sensitivity, Pre-registration -> Phase III (status kept)
  Highest status Discontinued / No Development Reported (7 pairs) -> excluded (no phase information).

Output: results/compiled/post_cutoff_compiled.tsv and compile_summary.json
"""
import json
from pathlib import Path

import numpy as np
import pandas as pd

ITEM = Path(__file__).resolve().parents[1]
PG1 = Path("../pg-1/data/processed/citeline-11182026/citeline-11182026-OOT-candidates.tsv")
SUPPORTED = {"Strong", "Very Strong"}

PHASE_MAIN = {"Phase I Clinical Trial": "I", "Phase I/II Clinical Trial": "II", "Phase II Clinical Trial": "II",
              "Phase II/III Clinical Trial": "III", "Phase III Clinical Trial": "III",
              "Pre-registration": "Launched", "Registered": "Launched", "Launched": "Launched"}
PHASE_LOW = {**PHASE_MAIN, "Phase I/II Clinical Trial": "I", "Phase II/III Clinical Trial": "II"}
PHASE_PREREG3 = {**PHASE_MAIN, "Pre-registration": "III"}
ORDER = {"I": 1, "II": 2, "III": 3, "Launched": 4}


def succ(phase, status):
    """-> (succ_p_1, succ_1_2, succ_2_3, succ_3_a) with None = unresolved."""
    if phase is None:
        return (None,) * 4
    k = ORDER[phase]
    if phase == "Launched":
        return (True,) * 4
    out = [True] + [True if k > i else None for i in (1, 2, 3)]
    if status == "historical":
        out[k] = False
    return tuple(out)


def read_result(path):
    j = json.loads(Path(path).read_text())
    r = j["response"]
    txt = "".join(c.get("text", "") for o in r["output"] if o.get("type") == "message"
                  for c in o.get("content", []) if c.get("type") == "output_text")
    a = json.loads(txt)
    u = r.get("usage") or {}
    return dict(verdict=a["verdict"], **{k: a["scores"].get(k) for k in ["HGC", "BIO_COH", "FUNC_ANIMAL", "CONSISTENCY", "ICES"]},
                model=r.get("model"), input_tokens=u.get("input_tokens"), output_tokens=u.get("output_tokens"),
                created_at=r.get("created_at"))


def main():
    d = pd.read_csv(ITEM / "data" / "post_cutoff_pairs.tsv", sep="\t", keep_default_na=False)
    hs = pd.read_csv(ITEM / "data" / "post_cutoff_human_support.tsv", sep="\t")
    d = d.merge(hs, on="uid", how="left", validate="1:1")

    rows = []
    for _, r in d.iterrows():
        cands = [(r.existing_result, "streaming_2025"),
                 (str(ITEM / "results" / "full" / "raw" / r.raw_name), "batch_2026")]
        rec = {"gpt5_source": None}
        for p, src in cands:
            if p and Path(p).exists():
                rec = {"gpt5_source": src, "gpt5_file": p, **read_result(p)}
                break
        rows.append(rec)
    g = pd.DataFrame(rows)
    d = pd.concat([d.reset_index(drop=True), g], axis=1)
    d["gpt5_supported"] = np.where(d.verdict.isna(), np.nan, d.verdict.isin(SUPPORTED))

    st = d["Current Development Status"]
    for name, mp in (("main", PHASE_MAIN), ("low", PHASE_LOW), ("prereg3", PHASE_PREREG3)):
        ph = d["Highest Status Reached"].map(mp)
        d[f"phase_{name}"] = ph
        s = [succ(p if isinstance(p, str) else None, x) for p, x in zip(ph, st)]
        for i, col in enumerate(["succ_p_1", "succ_1_2", "succ_2_3", "succ_3_a"]):
            d[f"{col}_{name}"] = [t[i] for t in s]

    oot = pd.read_csv(PG1, sep="\t")
    oot["uid"] = oot.Gene + "-" + oot["MeSH ID"]
    d = d.merge(oot[["uid", "Label", "Post-cutoff Events Administrative Only"]].rename(
        columns={"Label": "oot_label", "Post-cutoff Events Administrative Only": "oot_admin_only"}), on="uid", how="left")

    out = ITEM / "results" / "compiled"
    out.mkdir(parents=True, exist_ok=True)
    d.drop(columns=["raw_name"]).to_csv(out / "post_cutoff_compiled.tsv", sep="\t", index=False)
    summ = {
        "pairs": len(d),
        "with_gpt5_result": int(d.verdict.notna().sum()),
        "by_source": d.gpt5_source.value_counts(dropna=False).to_dict(),
        "models": d.model.value_counts().to_dict(),
        "verdicts": d.verdict.value_counts().to_dict(),
        "gpt5_supported": int(np.nansum(d.gpt5_supported.astype(float))),
        "human_supported": int(d.human_supported.sum()),
        "genetic_insight_cohort": int((d.genetic_insight != "none").sum()),
        "excluded_no_phase": int(d.phase_main.isna().sum()),
        "oot_candidates": int(d.oot_label.notna().sum()),
    }
    (out / "compile_summary.json").write_text(json.dumps({k: (v if not isinstance(v, dict) else {str(a): b for a, b in v.items()}) for k, v in summ.items()}, indent=2))
    print(json.dumps(summ, indent=1, default=str))


if __name__ == "__main__":
    main()
