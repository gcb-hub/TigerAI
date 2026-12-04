"""Item #4, step 3: development outcome by independent-check status (free, offline).

Relative success Phase I -> Launch, RS = P(launch | flag) / P(launch | not flag), all 13,022 pairs (each pair
entered Phase I), with a 95% CI by the Katz log method; same definition as item-03 13_l5_v1_rs.R.
Also lists launched pairs where the databases held human genetic evidence that the model missed (false negatives
an independent layer catches).

Input: results/type_comparison.tsv (01_independent.py), item-03 outputs.tsv, GCBHub-V2/pp_13k.tsv
Output: results/OUTCOMES.md
"""
import math
from pathlib import Path

import pandas as pd

HERE = Path(__file__).resolve().parent
OUT = HERE.parent / 'results'
I3 = HERE.parents[1] / 'item-03' / 'results'
HUMAN = {'gwas', 'mendelian', 'burden', 'qtl'}


def rs(flag, launched):
    a, n1 = int((flag & launched).sum()), int(flag.sum())
    c, n0 = int((~flag & launched).sum()), int((~flag).sum())
    if not a or not c or not n1 or not n0:
        return f'{a}/{n1}', float('nan'), float('nan'), float('nan')
    r = (a / n1) / (c / n0)
    se = math.sqrt(1 / a - 1 / n1 + 1 / c - 1 / n0)
    return f'{a}/{n1}', r, math.exp(math.log(r) - 1.96 * se), math.exp(math.log(r) + 1.96 * se)


def main():
    t = pd.read_csv(OUT / 'type_comparison.tsv', sep='\t', keep_default_na=False)
    o = pd.read_csv(I3 / 'outputs.tsv', sep='\t', dtype=str, keep_default_na=False)
    o = o[o.run == 'stream'].set_index('pair')
    pp = pd.read_csv('../GCBHub-V2/pp_13k.tsv', sep='\t', dtype=str, keep_default_na=False).set_index('uid')
    h = t[t.type.isin(HUMAN)].groupby('uid').agg(
        db=('db_n_at_indication', lambda s: (s > 0).any()),
        rec=('status', lambda s: (s == 'recalled').any()),
        mfor=('model_for', lambda s: (s > 0).any()))
    d = pd.DataFrame({'ICES': o.ICES.astype(float), 'phase': pp.ccat.reindex(o.index),
                      'year': pp.year_launch.reindex(o.index),
                      'minikel': (pp.target_status.reindex(o.index) == 'genetically supported target')})
    d = d.join(h)
    d['sup'] = d.ICES >= 4
    d['launched'] = d.phase == 'Launched'
    rows = [
        ('Model: ICES >= 4', d.sup),
        ('Databases: human genetic evidence at the indication', d.db),
        ('Minikel human-genetic support (reference)', d.minikel),
        ('ICES >= 4 AND databases have evidence (corroborated)', d.sup & d.db),
        ('ICES >= 4, databases have none (model only)', d.sup & ~d.db),
        ('ICES < 4, databases have evidence (model missed or down-weighted)', ~d.sup & d.db),
        ('Either: ICES >= 4 OR databases have evidence', d.sup | d.db),
    ]
    L = ['# Development outcome by independent-check status', '',
         'RS = P(launch | flag) / P(launch | not flag) over all 13,022 pairs (all entered Phase I); 95% CI Katz log. '
         '"Databases" = Minikel association table + Open Targets Platform genetic sources at MeSH similarity >= 0.8 '
         'with Minikel strength filters (01_independent.py). Outcomes (Citeline) were never given to the model.', '',
         '| flag | launched / flagged | RS I→Launch [95% CI] |', '|---|--:|--:|']
    for name, f in rows:
        x, r, lo, hi = rs(f.fillna(False).astype(bool), d.launched)
        L.append(f'| {name} | {x} | {r:.2f} [{lo:.2f}–{hi:.2f}] |')
    miss = d[(~d.sup) & d.db & d.launched].sort_values('ICES')
    L += ['', f'## Launched pairs where the databases held human genetic evidence but ICES < 4 ({len(miss)})', '',
          'Candidate false negatives an independent check catches: database evidence exists at the indication, the '
          'model did not weigh it. Candidates, not verdicts: some come from MeSH similarity treating related diseases '
          'as the same (F9 × Hemophilia A matches Hemophilia B evidence), and some drugs act on a target without a '
          'genetic rationale. Status per type in `type_comparison.tsv`.', '',
          '| pair | ICES | launch year | model on DB-held types |', '|---|--:|--:|---|']
    tt = t[t.type.isin(HUMAN) & (t.db_n_at_indication > 0)]
    for uid, r in miss.head(40).iterrows():
        st = ', '.join(f'{a.type}: {a.status.replace("_", " ")}' for a in tt[tt.uid == uid].itertuples())
        yr = r.year if r.year and r.year != 'NA' else '—'
        L.append(f'| {uid} | {r.ICES:.1f} | {yr} | {st} |')
    if len(miss) > 40:
        L.append(f'| … {len(miss) - 40} more | | | |')
    (OUT / 'OUTCOMES.md').write_text('\n'.join(L) + '\n')
    print('\n'.join(L[:16]))
    print(f'... {len(miss)} launched false negatives listed')


if __name__ == '__main__':
    main()
