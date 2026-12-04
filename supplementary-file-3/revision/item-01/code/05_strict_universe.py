"""
Item #1 step 5 (primary analysis from 2026-11-22, supersedes step 4): restrict the universe to item #5's STRICT set.

Universe = the 1,711 item #5 pairs whose programme was resolved after the GPT-5 cutoff (OOT: launched >= 2025 or
became inactive after 1 Oct 2024), on the 670 indications of the 13k cohort (all with genetic insight).
Item #5 file: revision/item-05/results/compiled/post_cutoff_compiled.tsv, rows with a non-missing oot_label.
Approval pairs = universe pairs behind a first US approval on/after 2024-10-01 (step 1); background = the rest.

Run after 02_join_scores.py, with the pg-1 venv:
    ../pg-1/.venv/bin/python revision/item-01/code/05_strict_universe.py

Outputs (revision/item-01/results/):
  strict_universe_hit_rates.tsv
  strict_universe_pairs.tsv
"""
import importlib.util
import sys
from pathlib import Path

import pandas as pd

ITEM = Path(__file__).resolve().parents[1]
RES = ITEM / "results"
OOT = ITEM.parent / "item-05/results/compiled/post_cutoff_compiled.tsv"
sys.path.insert(0, "../pg-1")
spec = importlib.util.spec_from_file_location("join", ITEM / "code/02_join_scores.py")
join = importlib.util.module_from_spec(spec)
spec.loader.exec_module(join)


def main() -> None:
    comp = pd.read_csv(OOT, sep="\t", low_memory=False, usecols=["uid", "oot_label"])
    strict_uids = set(comp.loc[comp.oot_label.notna(), "uid"])
    scores = join.load_scores()
    universe = scores[(scores.source == "new") & scores.uid.isin(strict_uids)]
    assert len(universe) == len(strict_uids), (len(universe), len(strict_uids))

    sp = pd.read_csv(RES / "approval_pairs_scored.tsv", sep="\t", low_memory=False)
    sp = sp[(sp.source == "new") & sp.uid.isin(strict_uids)]
    up = sp.drop_duplicates("uid")
    bg = universe[~universe.uid.isin(up.uid)]

    first = sp.loc[sp.pair_novelty.eq("first approval of pair"), "uid"]
    strict = sp.loc[sp.pair_novelty.eq("first approval of pair") & ~sp.follow_on & ~sp.vague_disease, "uid"]
    rows = [
        join.rate_row("all approval pairs", up, bg),
        join.rate_row("pair first approved now (no earlier approval, any drug/country)", up[up.uid.isin(first)], bg),
        join.rate_row("  ... excluding follow-on products and organ-level MeSH terms (first-ever)", up[up.uid.isin(strict)], bg),
        join.rate_row("single-target drugs", up[up.n_targets == 1], bg),
    ]
    hr = pd.DataFrame(rows)
    hr.insert(1, "background_pairs", len(bg))
    hr.to_csv(RES / "strict_universe_hit_rates.tsv", sep="\t", index=False)

    per = (sp.groupby("uid")
             .agg(gene=("gene", "first"), mesh_term=("mesh_term", "first"), verdict=("verdict", "first"),
                  ICES=("ICES", "first"), HGC=("HGC", "first"), human_supported=("human_supported", "first"),
                  drugs=("drug", lambda x: "; ".join(dict.fromkeys(x))), first_us_date=("first_us_date", "min"),
                  first_approval=("pair_novelty", lambda x: (x == "first approval of pair").any()),
                  all_follow_on=("follow_on", "all"), vague_disease=("vague_disease", "first"))
             .reset_index())
    per["first_ever"] = per.uid.isin(strict)
    per["tigerai_supported"] = per.verdict.isin(join.SUPPORTED)
    per = per.sort_values(["tigerai_supported", "first_ever", "ICES"], ascending=False)
    per.to_csv(RES / "strict_universe_pairs.tsv", sep="\t", index=False)

    print(f"strict universe {len(universe)} = {len(up)} approval pairs + {len(bg)} background")
    print(hr[["set", "approval_pairs", "tigerai_n", "tigerai_pct", "tigerai_bg_pct", "tigerai_OR", "tigerai_p",
              "human_n", "human_pct", "human_bg_pct", "human_OR", "human_p"]].to_string(index=False))
    print(per[per.tigerai_supported][["gene", "mesh_term", "verdict", "ICES", "human_supported", "drugs",
                                      "first_us_date", "first_ever"]].to_string(index=False))


if __name__ == "__main__":
    main()
