"""
Item #1 step 4 (primary analysis from 2026-11-22): restrict the pair universe to item #5's post-cutoff pairs.

Universe = the 6,819 item #5 gene-MeSH pairs (outcome after 1 Oct 2024, not in the 13,022-pair manuscript cohort),
all scored by TigerAI. Approval pairs = those behind a first US approval on/after 2024-10-01 (step 1);
background = the remaining item #5 pairs. The 13k cohort is not used.

Run after 02_join_scores.py, with the pg-1 venv:
    ../pg-1/.venv/bin/python revision/item-01/code/04_new_universe.py

Outputs (revision/item-01/results/):
  new_universe_hit_rates.tsv   hit rates within the item #5 universe
  new_universe_pairs.tsv       one row per approval pair in the universe (supported first)
"""
import importlib.util
import sys
from pathlib import Path

import pandas as pd

ITEM = Path(__file__).resolve().parents[1]
RES = ITEM / "results"
sys.path.insert(0, "../pg-1")
spec = importlib.util.spec_from_file_location("join", ITEM / "code/02_join_scores.py")
join = importlib.util.module_from_spec(spec)
spec.loader.exec_module(join)


def main() -> None:
    scores = join.load_scores()
    universe = scores[scores.source == "new"]
    sp = pd.read_csv(RES / "approval_pairs_scored.tsv", sep="\t", low_memory=False)
    sp = sp[sp.source == "new"]          # every item #5 pair is scored, so nothing is dropped here
    up = sp.drop_duplicates("uid")
    bg = universe[~universe.uid.isin(up.uid)]

    first = sp.loc[sp.pair_novelty.eq("first approval of pair"), "uid"]
    strict = sp.loc[sp.pair_novelty.eq("first approval of pair") & ~sp.follow_on & ~sp.vague_disease, "uid"]
    rows = [
        join.rate_row("all approval pairs", up, bg),
        join.rate_row("pair first approved now (no earlier approval, any drug/country)", up[up.uid.isin(first)], bg),
        join.rate_row("  ... excluding follow-on products and organ-level MeSH terms (strict)", up[up.uid.isin(strict)], bg),
        join.rate_row("single-target drugs", up[up.n_targets == 1], bg),
        join.rate_row("genetic-insight indications", up[up.gi], bg[bg.gi]),
    ]
    hr = pd.DataFrame(rows)
    hr.insert(1, "background_pairs", [len(bg)] * 3 + [len(bg), int(bg.gi.sum())])
    hr.to_csv(RES / "new_universe_hit_rates.tsv", sep="\t", index=False)

    per = (sp.groupby("uid")
             .agg(gene=("gene", "first"), mesh_term=("mesh_term", "first"), verdict=("verdict", "first"),
                  ICES=("ICES", "first"), HGC=("HGC", "first"), human_supported=("human_supported", "first"),
                  drugs=("drug", lambda x: "; ".join(dict.fromkeys(x))), first_us_date=("first_us_date", "min"),
                  first_approval=("pair_novelty", lambda x: (x == "first approval of pair").any()),
                  all_follow_on=("follow_on", "all"), vague_disease=("vague_disease", "first"))
             .reset_index())
    per["strict"] = per.uid.isin(strict)
    per["tigerai_supported"] = per.verdict.isin(join.SUPPORTED)
    per = per.sort_values(["tigerai_supported", "strict", "ICES"], ascending=False)
    per.to_csv(RES / "new_universe_pairs.tsv", sep="\t", index=False)

    print(f"universe {len(universe)} = {len(up)} approval pairs + {len(bg)} background")
    print(hr[["set", "approval_pairs", "tigerai_n", "tigerai_pct", "tigerai_bg_pct", "tigerai_OR", "tigerai_p",
              "human_n", "human_pct", "human_bg_pct", "human_OR", "human_p"]].to_string(index=False))
    print(per[per.tigerai_supported & per.strict][["gene", "mesh_term", "verdict", "ICES", "HGC", "human_supported",
                                                     "drugs", "first_us_date"]].to_string(index=False))


if __name__ == "__main__":
    main()
