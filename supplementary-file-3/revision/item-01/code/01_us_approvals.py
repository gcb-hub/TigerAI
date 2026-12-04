"""
Item #1 step 1: first US (FDA) approvals on/after GPT-5's knowledge cutoff, from Citeline.

Run with the pg-1 venv (reuses pg-1's MeSH map, gene map and pp_13k symbol renames):
    ../pg-1/.venv/bin/python revision/item-01/code/01_us_approvals.py

Unit = drug x Citeline disease. A drug-disease is a post-cutoff FDA approval when
  (a) Citeline's per-disease lines (parallel to 'Drug Disease') contain a USA line with
      Current Status Launched or Registered (approved in the US; Pre-registration is NOT counted), and
  (b) its FIRST US approval/launch date is >= 2024-10-01. The date is the earliest event of type
      First/New/Supplemental Approval or First/New Launch whose details name the US ("The US") and
      this disease (Citeline name, normalized, or the same MeSH ID). If no event names the disease,
      the US launch year on the per-disease line decides (>= 2025 = post-cutoff; 2024 = ambiguous,
      dropped and counted). Any US approval/launch of the same disease before the cutoff excludes it,
      so a supplemental approval for an already-approved indication is not counted as new.
Event lists are parallel newline lists; 264 drugs have more detail lines than dates (misaligned
tail). They are kept but flagged `events_aligned = False`; check selected examples by hand.

Outputs (revision/item-01/results/):
  us_approvals_post_cutoff.tsv  one row per drug-disease approval (with genes, MeSH, dates)
  us_approval_pairs.tsv         one row per approval x target gene (T-I pair uid GENE-MESH)
  ambiguous_launch_year_2024.tsv  US launch year 2024 but no dated US event: resolve against FDA lists
  step1_report.json
"""
import json
import sys
from datetime import datetime
from pathlib import Path

PG1 = Path("../pg-1")
sys.path.insert(0, str(PG1))

import pandas as pd  # noqa: E402

from pipeline.step2_drug_disease import detail_tokens, load_gene_map  # noqa: E402
from pipeline.step4_mesh_pairs import load_mesh_map, normalize_name  # noqa: E402

SNAP = "citeline-11182026"
CUTOFF = datetime(2024, 10, 1)
OUT = Path(__file__).resolve().parents[1] / "results"
APPROVAL_TYPES = {"First Approval", "New Approval", "Supplemental Approval", "First Launch", "New Launch"}
US_APPROVED = {"Launched", "Registered"}
# US launch year 2024 but no dated US event in Citeline; dates from FDA Novel Drug Approvals 2024
# (see data/SOURCES.md). The other 10 ambiguous rows are pre-cutoff or biosimilar/generic products.
MANUAL_US_DATES = {("inavolisib", "Cancer, breast"): "2024-10-10", ("zanidatamab", "Cancer, biliary"): "2024-11-20"}


def lines(v) -> list[str]:
    return [p.strip() for p in str(v).split("\n")] if pd.notna(v) else []


def parse_date(s):
    try:
        return datetime.strptime(s, "%Y/%m/%d")
    except (ValueError, TypeError):
        return None


def main() -> None:
    OUT.mkdir(parents=True, exist_ok=True)
    mesh = load_mesh_map()
    gene_map = load_gene_map()
    cols = ["Generic Drug Name", "Citeline Drug ID", "Drug Names", "Drug Disease", "Drug Country",
            "Current Status", "Launch Year", "Event Date", "Event Type", "Event Details",
            "Target Entrez Gene ID", "Mechanism Of Action", "Drug Type", "Company", "Record URL"]
    m = pd.read_parquet(PG1 / f"data/interim/{SNAP}/step1_merged.parquet", columns=cols)

    def mesh_of(name):
        hit, _ = mesh.lookup(name)
        return hit[0] if hit and str(hit[0]).startswith("D") else None

    diag = m["Drug Type"].astype(str).str.contains("Diagnostic", case=False, na=False)
    m = m[~diag]
    ambiguous = []
    rows, counts = [], {"dropped_diagnostic_drugs": int(diag.sum()), "drugs": len(m), "us_approved_drug_disease": 0, "dropped_launch_year_2024_no_event": 0,
                        "dropped_pre_cutoff": 0, "no_event_used_launch_year": 0}
    for _, r in m.iterrows():
        dis, ctry, stat, ly = (lines(r[c]) for c in ["Drug Disease", "Drug Country", "Current Status", "Launch Year"])
        n = len(dis)
        if not n or not (len(ctry) == len(stat) == n):
            continue
        ly = ly + [""] * (n - len(ly))
        us = {}
        for d, c, s, y in zip(dis, ctry, stat, ly):
            if c == "USA" and s in US_APPROVED and not d.startswith("Diagnosis"):
                yy = int(y) if y.isdigit() else None
                us[d] = min(filter(None, [us.get(d), yy]), default=None) if d in us else yy
        if not us:
            continue
        dates, types, dets = (lines(r[c]) for c in ["Event Date", "Event Type", "Event Details"])
        aligned = len(dates) == len(types) == len(dets)
        # US approval/launch events: (date, type, details, tokens)
        evs = []
        for dt, ty, de in zip(dates, types, dets + [""] * len(dates)):
            if ty in APPROVAL_TYPES and ("The US" in de) and parse_date(dt):
                toks = detail_tokens(de)
                evs.append((parse_date(dt), ty, de, {normalize_name(t) for t in toks}, {mesh_of(t) for t in toks} - {None}))
        for d, us_year in us.items():
            counts["us_approved_drug_disease"] += 1
            key, mid = normalize_name(d), mesh_of(d)
            hits = [e for e in evs if key in e[3] or (mid and mid in e[4])]
            if hits:
                first = min(hits, key=lambda e: e[0])
                first_date, first_type, first_det, basis = first[0], first[1], first[2], "event"
            elif (r["Generic Drug Name"], d) in MANUAL_US_DATES:
                first_date = datetime.strptime(MANUAL_US_DATES[(r["Generic Drug Name"], d)], "%Y-%m-%d")
                first_type, first_det, basis = "First Approval", "FDA Novel Drug Approvals list", "manual_fda_list"
            else:
                first_date, first_type, first_det, basis = None, "", "", "us_launch_year"
            if first_date is not None:
                post = first_date >= CUTOFF and not (us_year is not None and us_year < 2024)
            else:
                if us_year is None:
                    continue
                if us_year == 2024:
                    counts["dropped_launch_year_2024_no_event"] += 1
                    ambiguous.append({"drug": r["Generic Drug Name"], "disease": d, "mesh_id": mid, "us_launch_year": us_year,
                                      "events_aligned": aligned, "record_url": r["Record URL"]})
                    continue
                post = us_year >= 2025
                counts["no_event_used_launch_year"] += post
            if not post:
                counts["dropped_pre_cutoff"] += 1
                continue
            ids = lines(r["Target Entrez Gene ID"])
            genes = sorted({gene_map.get(str(int(float(i))) if i.replace(".", "").isdigit() else i, "") for i in ids} - {""})
            rows.append({
                "drug": r["Generic Drug Name"], "citeline_id": r["Citeline Drug ID"],
                "brand_names": "; ".join(lines(r["Drug Names"])[:4]), "company": "; ".join(lines(r["Company"])[:2]),
                "disease": d, "mesh_id": mid, "mesh_term": (mesh.lookup(d)[0] or (None, None))[1],
                "first_us_date": first_date.date().isoformat() if first_date else "",
                "first_us_event": first_type, "first_us_details": first_det[:300], "us_launch_year": us_year,
                "date_basis": basis, "events_aligned": aligned,
                "genes": ";".join(genes), "n_targets": len(genes),
                "moa": "; ".join(lines(r["Mechanism Of Action"])), "drug_type": "; ".join(lines(r["Drug Type"])[:2]),
                "record_url": r["Record URL"],
            })
    a = pd.DataFrame(rows).sort_values(["first_us_date", "drug"])
    a.to_csv(OUT / "us_approvals_post_cutoff.tsv", sep="\t", index=False)
    p = a.assign(gene=a.genes.str.split(";")).explode("gene")
    p = p[p.gene.notna() & p.gene.ne("") & p.mesh_id.notna()]
    p["uid"] = p.gene + "-" + p.mesh_id
    p.drop(columns=["genes"]).to_csv(OUT / "us_approval_pairs.tsv", sep="\t", index=False)
    counts.update({
        "post_cutoff_approvals": len(a), "post_cutoff_drugs": int(a.drug.nunique()),
        "approvals_with_target": int((a.n_targets > 0).sum()), "approvals_with_mesh": int(a.mesh_id.notna().sum()),
        "approvals_misaligned_events": int((~a.events_aligned).sum()),
        "pairs": len(p), "unique_pairs": int(p.uid.nunique()),
        "by_year": a.first_us_date.str[:4].replace("", "launch-year-only").value_counts().to_dict(),
    })
    pd.DataFrame(ambiguous).to_csv(OUT / "ambiguous_launch_year_2024.tsv", sep="\t", index=False)
    (OUT / "step1_report.json").write_text(json.dumps(counts, indent=2, default=int))
    print(json.dumps(counts, indent=2, default=int))


if __name__ == "__main__":
    main()
