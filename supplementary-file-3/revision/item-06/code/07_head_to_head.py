"""
Head-to-head tests: does the ICES rubric beat the simple prompt once coverage is held equal?

Phase I -> Launched RS uses the same crude estimator as Minikel's advancement_rr() I-Launch row:
    RS = (launched_supported / N_supported) / (launched_unsupported / N_unsupported)
with launched = succ_3_a == TRUE and N = all pairs (all 13,022 reached Phase I). The script
checks this reproduces 2.744 (ICES) and 2.632 (human).

Analyses (paired bootstrap over T-I pairs, B = 2000, seed fixed):
  1. Coverage-matched RS: ICES thresholded to the same number of supported pairs as the simple
     prompt at >=Strong (705) and >=Moderate (928); difference ICES - simple.
  2. Launches captured at each method's own threshold (recall at equal precision).
  3. Threshold-free AUC for "launched" -- ICES continuous score, ICES 5-level verdict, simple
     5-level answer; all 13,022 pairs and the 8,906 completed programmes.

Usage (repo root):
  revision/item-06/.venv/bin/python revision/item-06/code/07_head_to_head.py
"""
import json
from pathlib import Path

import numpy as np
import pandas as pd

OUT = Path("revision/item-06/results/full_13k/analysis")
B, SEED = 2000, 20261118
LV = {"Insufficient": 0, "Weak": 1, "Moderate": 2, "Strong": 3, "Very Strong": 4}

base = pd.read_csv("data/pp_13k.tsv", sep="\t", usecols=["uid", "succ_3_a", "target_status", "hcat"])
pooled = pd.read_csv("result-compiled/openai-pooled.tsv", sep="\t", usecols=["file_name", "verdict", "ICES"]) \
    .rename(columns={"file_name": "uid"})
simple = pd.read_csv("revision/item-06/results/full_13k/simple-prompt-13k.tsv", sep="\t", usecols=["uid", "simple_answer"])
d = base.merge(pooled, on="uid").merge(simple, on="uid")
assert len(d) == 13022
launched = (d["succ_3_a"] == True).to_numpy()  # noqa: E712
ices = d["ICES"].to_numpy(float)
ices_lv = d["verdict"].map(LV).to_numpy()
simp_lv = d["simple_answer"].map(LV).to_numpy()
human = (d["target_status"] == "genetically supported target").to_numpy()
completed = d["hcat"].notna().to_numpy()


def rs(flag, y=launched):
    a, b = flag, ~flag
    return (y[a].mean()) / (y[b].mean())


assert abs(rs(ices >= 4) - 2.7443) < 1e-3 and abs(rs(human) - 2.6322) < 1e-3, "estimator mismatch"


def auc(score, y):
    # Mann-Whitney AUC with ties counted 1/2
    r = pd.Series(score).rank().to_numpy()
    n1, n0 = y.sum(), (~y).sum()
    return (r[y].sum() - n1 * (n1 + 1) / 2) / (n1 * n0)


def top_k(score, k):
    """Flag exactly the k highest scores (ties at the cut broken at random, fixed seed)."""
    rng = np.random.default_rng(0)
    order = np.lexsort((rng.random(len(score)), -score))
    f = np.zeros(len(score), bool)
    f[order[:k]] = True
    return f


simple_strong = simp_lv >= 3
simple_mod = simp_lv >= 2
k_strong, k_mod = int(simple_strong.sum()), int(simple_mod.sum())
ices_k_strong, ices_k_mod = top_k(ices, k_strong), top_k(ices, k_mod)

rng = np.random.default_rng(SEED)
n = len(d)
idx_all = [rng.integers(0, n, n) for _ in range(B)]


def boot(stat):
    v = np.array([stat(i) for i in idx_all])
    return np.nanpercentile(v, [2.5, 97.5])


res = {}
# ---- 1. coverage-matched RS ---------------------------------------------------------
for name, s_flag, i_flag, k in (("matched_705 (simple >=Strong)", simple_strong, ices_k_strong, k_strong),
                                ("matched_928 (simple >=Moderate)", simple_mod, ices_k_mod, k_mod)):
    est = rs(i_flag) - rs(s_flag)
    ci = boot(lambda i: rs(i_flag[i], launched[i]) - rs(s_flag[i], launched[i]))
    res[name] = dict(k=k, ices_min_score_included=float(ices[i_flag].min()),
                     RS_ICES=round(rs(i_flag), 3), RS_simple=round(rs(s_flag), 3),
                     launched_ICES=int(launched[i_flag].sum()), launched_simple=int(launched[s_flag].sum()),
                     diff=round(est, 3), diff_95CI=[round(x, 3) for x in ci])

# ---- 2. launches captured at each method's own operating threshold --------------------
for name, f in (("human", human), ("ICES >=4", ices >= 4), ("simple >=Strong", simple_strong)):
    res[f"captured::{name}"] = dict(n_supported=int(f.sum()), launched_captured=int(launched[f].sum()),
                                    share_of_all_launches=round(launched[f].sum() / launched.sum(), 3),
                                    precision=round(launched[f].mean(), 3), RS=round(rs(f), 3))
res["captured::ICES_minus_simple"] = dict(
    extra_launches=int(launched[ices >= 4].sum() - launched[simple_strong].sum()),
    extra_launches_95CI=[int(x) for x in boot(lambda i: launched[i][(ices >= 4)[i]].sum() - launched[i][simple_strong[i]].sum())])

# ---- 3. threshold-free AUC ----------------------------------------------------------
for sub, m in (("all_13022", np.ones(n, bool)), ("completed_8906", completed)):
    y = launched[m]
    a = {k: auc(v[m], y) for k, v in (("ICES_score", ices), ("ICES_verdict", ices_lv), ("simple", simp_lv))}
    idx_sub = np.flatnonzero(m)
    rng2 = np.random.default_rng(SEED)
    diffs = {"ICES_score - simple": [], "ICES_verdict - simple": []}
    for _ in range(B):
        j = idx_sub[rng2.integers(0, len(idx_sub), len(idx_sub))]
        yj = launched[j]
        s_auc = auc(simp_lv[j], yj)
        diffs["ICES_score - simple"].append(auc(ices[j], yj) - s_auc)
        diffs["ICES_verdict - simple"].append(auc(ices_lv[j], yj) - s_auc)
    res[f"AUC::{sub}"] = {**{k: round(v, 4) for k, v in a.items()},
                          **{k: dict(diff=round(float(np.mean(v)), 4),
                                     CI95=[round(x, 4) for x in np.percentile(v, [2.5, 97.5])])
                             for k, v in diffs.items()}}

# ---- 4. RS at each method's own operating threshold, per transition (paired) ---------
b2 = pd.read_csv("data/pp_13k.tsv", sep="\t", usecols=["uid", "succ_1_2", "succ_2_3", "succ_3_a"]).set_index("uid").loc[d["uid"]]
I_op, S_op = ices >= 4, simple_strong
trans = {k: (b2[c].notna().to_numpy(), (b2[c] == True).to_numpy())  # noqa: E712
         for k, c in (("I->II", "succ_1_2"), ("II->III", "succ_2_3"), ("III->Launch", "succ_3_a"))}
trans["I->Launch"] = (np.ones(n, bool), launched)


def rs_t(f, ok, y):
    return (y[f & ok].sum() / (f & ok).sum()) / (y[~f & ok].sum() / (~f & ok).sum())


for k, (ok, y) in trans.items():
    bs = np.array([rs_t(I_op[i], ok[i], y[i]) - rs_t(S_op[i], ok[i], y[i]) for i in idx_all])
    res[f"own_threshold::{k}"] = dict(RS_ICES=round(rs_t(I_op, ok, y), 3), RS_simple=round(rs_t(S_op, ok, y), 3),
                                      diff=round(rs_t(I_op, ok, y) - rs_t(S_op, ok, y), 3),
                                      diff_95CI=[round(x, 3) for x in np.percentile(bs, [2.5, 97.5])],
                                      boot_p_two_sided=round(float(2 * min((bs <= 0).mean(), (bs >= 0).mean())), 3))

(OUT / "head_to_head.json").write_text(json.dumps(res, indent=2))
print(json.dumps(res, indent=2))
