"""
Item #1 step 3: candidate table + evidence extraction for the showcased examples.

Run with the pg-1 venv:
    ../pg-1/.venv/bin/python revision/item-01/code/03_examples.py

Candidate filters (all mechanical, recorded per row):
  * first US approval of the drug-indication on/after 2024-10-01 (step 1)
  * TigerAI-supported (Strong / Very Strong) for at least one target of the drug
  * the gene-indication pair had NO approval (any drug, any country) before the cutoff ("first approval of pair")
  * not a follow-on product (biosimilar/generic/reformulation) and not a vague "unspecified" disease
The showcased ~10 examples (EXAMPLES below) are a hand-picked, therapeutically diverse subset of these candidates;
the full list is written so the selection can be audited. MISSES are notable first-in-class approvals TigerAI did not support.

Outputs (revision/item-01/results/):
  candidates_supported_novel.tsv   all candidates (drug-indication level, best-scoring target)
  examples.tsv                     showcased examples + misses, one row per drug-indication-gene
  examples_evidence.json           TigerAI's own verdict, scores and cited evidence per pair (from the stored runs)
"""
import json
from pathlib import Path

import pandas as pd

RES = Path(__file__).resolve().parents[1] / "results"
DATA = Path(__file__).resolve().parents[1] / "data"

# (drug prefix, Citeline disease) -> showcased. Chosen for: FDA novel approval or first approval of the mechanism in the
# indication, therapeutic-area diversity, and a mix of TigerAI+human vs TigerAI-only support.
EXAMPLES = [
    ("revumenib", "Cancer, leukaemia, acute myelogenous"),
    ("daraxonrasib", "Cancer, pancreatic"),
    ("belzutifan", "Cancer, adrenal"),
    ("baxdrostat", "Hypertension, unspecified"),
    ("sibeprenlimab", "Berger's disease"),
    ("atacicept", "Berger's disease"),
    ("pegcetacoplan", "C3 Glomerulopathy"),
    ("iptacopan", "C3 Glomerulopathy"),
    ("garetosmab", "Fibrodysplasia ossificans progressiva"),
    ("zilurgisertib", "Fibrodysplasia ossificans progressiva"),
    ("zilganersen", "Alexander disease"),
    ("lunsotogene parvec", "Hearing loss"),
    ("deucravacitinib", "Arthritis, psoriatic"),
    ("oveporexton", "Narcolepsy"),
]
MISSES = [
    ("brensocatib", "Bronchiectasis, non-cystic fibrosis"),
    ("fitusiran", "Haemophilia A"),
    ("concizumab", "Haemophilia A"),
    ("suzetrigine", "Pain, post-operative"),
    ("apitegromab", "Muscular atrophy, spinal"),
]


def evidence(path: str) -> dict:
    d = json.load(open(path))
    for o in d["response"]["output"]:
        if o.get("type") == "message":
            ans = json.loads(o["content"][0]["text"])
            ans["model"] = d["response"].get("model")
            ans["usage"] = d["response"].get("usage")
            return ans
    return {}


def main() -> None:
    s = pd.read_csv(RES / "approval_pairs_scored.tsv", sep="\t")
    fda = pd.read_csv(DATA / "fda_novel_approvals_post_cutoff.tsv", sep="\t")
    stems = [i.lower().split(",")[0].split(" and ")[0].split()[0].split("-")[0] for i in fda.ingredient]
    s["fda_novel_cder"] = s.drug.str.lower().map(lambda d: any(d.startswith(t) for t in stems))
    s = s[s.scored]

    cand = s[s.gpt5_supported & s.pair_novelty.eq("first approval of pair") & ~s.follow_on & ~s.vague_disease]
    best = (cand.sort_values("ICES", ascending=False)
            .groupby(["drug", "disease"], as_index=False).first()
            .sort_values(["fda_novel_cder", "ICES"], ascending=[False, False]))
    cols = ["drug", "brand_names", "disease", "mesh_term", "first_us_date", "first_us_event", "gene", "n_targets",
            "source", "verdict", "ICES", "HGC", "BIO_COH", "FUNC_ANIMAL", "CONSISTENCY", "human_supported",
            "hist_phase", "fda_novel_cder", "events_aligned", "record_url"]
    best[cols].to_csv(RES / "candidates_supported_novel.tsv", sep="\t", index=False)

    def pick(spec, role):
        out = []
        for drug, dis in spec:
            x = s[s.drug.str.lower().str.startswith(drug) & s.disease.eq(dis)]
            if x.empty:
                raise SystemExit(f"example not found: {drug} / {dis}")
            out.append(x.assign(role=role))
        return pd.concat(out)
    ex = pd.concat([pick(EXAMPLES, "example"), pick(MISSES, "miss")])
    ex = ex.drop_duplicates(["drug", "disease", "gene"])
    ex[["role"] + cols + ["pair_novelty", "prior_drugs", "uid", "gpt5_file"]].to_csv(RES / "examples.tsv", sep="\t", index=False)

    ev = {}
    for _, r in ex.iterrows():
        ev[f"{r.drug} | {r.disease} | {r.uid}"] = {"role": r.role, **evidence(r.gpt5_file)}
    (RES / "examples_evidence.json").write_text(json.dumps(ev, indent=1, ensure_ascii=False))
    print(f"candidates (drug-indication): {len(best)}  (FDA CDER novel: {int(best.fda_novel_cder.sum())})")
    print(ex[["role", "drug", "disease", "first_us_date", "gene", "verdict", "ICES", "HGC", "human_supported",
              "source", "hist_phase", "pair_novelty"]].to_string())


if __name__ == "__main__":
    main()
