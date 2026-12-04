"""Supplementary Table SX draft: all 95 first-ever FDA approval pairs of the R1Q1 set.

The released set is 13,022 benchmark + 1,711 post-cutoff pairs. 14 of the 95 approval pairs are post-cutoff pairs outside
the 1,711, so this table carries the full assessment (scores, rationale, citations, verification labels) for every row,
which releases those 14 through Table SX.

Sheets: pairs (one row per pair), evidence (one row per claim, with the verification action of each cited record).
Output: results/table_SX_fda_first_approvals.xlsx. Free and offline. Run with the pg-1 venv.
"""
import importlib.util
import json
from pathlib import Path

import pandas as pd

ITEM = Path(__file__).resolve().parents[1]
REV = ITEM.parent
RES = ITEM / "results"
spec = importlib.util.spec_from_file_location("r1q1", ITEM / "code/06_r1q1_examples.py")
r1q1 = importlib.util.module_from_spec(spec)
spec.loader.exec_module(r1q1)
join = r1q1.join


def first_ever_pairs() -> pd.DataFrame:
    """Same selection as 06_r1q1_examples.py."""
    sp = pd.read_csv(RES / "approval_pairs_scored.tsv", sep="\t", low_memory=False)
    sp["key"] = list(zip(sp.drug.str.replace(r" (citrate|hydrochloride)$", "", regex=True), sp.mesh_term))
    sp["not_first"] = sp.key.isin(r1q1.NOT_FIRST)
    first = (sp.pair_novelty.eq("first approval of pair") & ~sp.follow_on & ~sp.vague_disease
             & sp.scored.astype(bool) & ~sp.not_first)
    first &= ~sp.uid.isin(sp.loc[sp.not_first, "uid"])
    return sp[first].copy()


def main() -> None:
    fe = first_ever_pairs()
    fda = pd.read_csv(ITEM / "data/fda_novel_approvals_post_cutoff.tsv", sep="\t")
    stems = {r.ingredient.split(",")[0].split()[0].lower(): (r.approval_date, r.brand) for r in fda.itertuples()}

    def fda_date(r):
        d = r.drug.lower()
        c = next((v for s, v in stems.items() if d.startswith(s)), None)
        if c and str(c[0]) >= "2024-10-01":
            return c[0], f"FDA CDER Novel Drug Approvals ({c[1]})"
        if r.key in r1q1.FDA_CHECK:
            return r1q1.FDA_CHECK[r.key]
        return r.first_us_date, "Citeline first US approval event"

    fe[["fda_date", "fda_source"]] = [fda_date(r) for r in fe.itertuples()]

    scores = join.load_scores().drop_duplicates("uid").set_index("uid")
    comp = pd.read_csv(REV / "item-05/results/compiled/post_cutoff_compiled.tsv", sep="\t", low_memory=False,
                       usecols=["uid", "oot_label"])
    strict = set(comp.loc[comp.oot_label.notna(), "uid"])

    tab = (fe.sort_values("fda_date").groupby("uid", as_index=False)
           .agg(gene=("gene", "first"), mesh_id=("mesh_id", "first"), mesh_term=("mesh_term", "first"),
                drugs=("drug", lambda s: "; ".join(dict.fromkeys(s))),
                first_fda_date=("fda_date", "first"), date_source=("fda_source", "first"),
                cohort=("source", "first")))
    tab["cohort"] = tab.cohort.map({"historical": "benchmark (13,022)", "new": "post-cutoff"})
    tab["in_main_release"] = [c.startswith("benchmark") or u in strict for u, c in zip(tab.uid, tab.cohort)]
    for col in ["verdict", "ICES", "HGC", "BIO_COH", "FUNC_ANIMAL", "CONSISTENCY", "human_supported", "gpt5_file"]:
        tab[col] = tab.uid.map(scores[col])
    tab["tigerai_supported"] = tab.verdict.isin(["Strong", "Very Strong"])

    # verification labels per claim (stream run = manuscript run)
    refs = pd.concat([pd.read_csv(REV / f"item-03/{d}/clean/refs_clean.tsv", sep="\t", low_memory=False)
                      for d in ("results", "results_postcutoff")])
    refs = refs[refs.run == "stream"]
    ref_lab = refs.groupby("claim_id").apply(
        lambda g: "; ".join(f"{a} ({r})" for a, r in zip(g.action, g.reason)), include_groups=False)

    ev_rows = []
    for r in tab.itertuples():
        f = Path(r.gpt5_file)
        d = json.loads(f.read_text())
        msg = [x for x in d["response"]["output"] if x.get("type") == "message"][-1]
        out = json.loads(msg["content"][0]["text"])
        evd = out.get("evidence", {})
        for sec in ("HGC", "BIO_COH", "FUNC_ANIMAL", "CONSISTENCY"):  # as item-03/code/01_extract.py
            for i, c in enumerate(evd.get(sec, []) or []):
                cid = f"{f.stem}|stream|{sec}|{i}"
                ev_rows.append({"uid": r.uid, "section": sec, "claim": c.get("summary"),
                                "citation": c.get("citation"), "verification": ref_lab.get(cid, "")})
        if isinstance(evd.get("ICES"), dict) and evd["ICES"].get("integration_summary"):
            ev_rows.append({"uid": r.uid, "section": "ICES integration summary",
                            "claim": evd["ICES"]["integration_summary"], "citation": "", "verification": ""})
    ev = pd.DataFrame(ev_rows)

    tab = tab.drop(columns="gpt5_file").sort_values("first_fda_date")
    out = RES / "table_SX_fda_first_approvals.xlsx"
    with pd.ExcelWriter(out) as w:
        tab.to_excel(w, sheet_name="pairs", index=False)
        ev.to_excel(w, sheet_name="evidence", index=False)
    print(f"{len(tab)} pairs ({tab.tigerai_supported.sum()} TigerAI supported, {tab.human_supported.sum()} human); "
          f"outside main release: {(~tab.in_main_release).sum()}; claims {len(ev)}, "
          f"claims with a verification label {(ev.verification != '').sum()}")
    print(f"-> {out}")


if __name__ == "__main__":
    main()
