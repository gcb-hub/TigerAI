"""Item #4, step 5: FDA approval overlay for the clinical layer (fixes ChEMBL lag). Display only.

Why: ChEMBL 37 (released 2026-05-01) is the newest release, but its curation lags approvals, e.g. sibeprenlimab
(FDA-approved 2025-11-25) and atacicept (2026-07-07) for IgA nephropathy are still Phase 2 / Phase 3 there.

What it does (public FDA data only; nothing here feeds a score):
  1. Drugs@FDA (openFDA bulk export, cache/fda/): which layer drugs have an approved NDA/BLA, and the date of the
     first original approval. Biologic suffixes (-csrk) and common salt words are ignored when matching names.
  2. FDA labels (openFDA bulk label export, subset extracted by 05a_fda_labels.py): the 'indications and usage'
     text of each approved NDA/BLA.
  3. A ChEMBL drug-indication row is upgraded to phase 4 only when that drug's label names the row's own ChEMBL
     indication (MeSH heading or entry term; longest match wins, so 'pulmonary arterial hypertension' never
     counts as 'hypertension'). ChEMBL's value is kept in chembl_max_phase_for_ind; phase_source says which
     source set the phase.
  4. CBER products (gene and cell therapies) are not in Drugs@FDA; the few post-cutoff ones verified for item #1
     against FDA press releases are added as pair-level events (table fda_pair_events).
  5. pair_clinical is recomputed; meta gains the FDA data dates.

Idempotent: every run starts again from ChEMBL's values. Snapshot of the pre-overlay file:
item-04/_snapshots/2026-11-29_pre_fda/clinical_layer.sqlite.

Run:  revision/item-03/.venv/bin/python revision/item-04/code/05_fda_overlay.py apps     # -> cache/fda/needed_apps.json
      <python with ijson> revision/item-04/code/05a_fda_labels.py                         # -> cache/fda/labels_subset.json
      revision/item-03/.venv/bin/python revision/item-04/code/05_fda_overlay.py build
"""
import gzip
import importlib.util
import json
import re
import shutil
import sqlite3
import sys
import time
from collections import defaultdict
from pathlib import Path

import pandas as pd

HERE = Path(__file__).resolve().parent
ITEM = HERE.parent
PROJECT = ITEM.parents[1]
FDA_DIR = ITEM / 'cache' / 'fda'
DRUGSFDA = FDA_DIR / 'drug-drugsfda-0001-of-0001.json'
SNAP = ITEM / '_snapshots' / '2026-11-29_pre_fda' / 'clinical_layer.sqlite'

_spec = importlib.util.spec_from_file_location('clin', HERE / '04_clinical.py')
clin = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(clin)
OUT_DB = clin.OUT_DB

SALTS = {'hydrochloride', 'hcl', 'mesylate', 'sodium', 'potassium', 'calcium', 'magnesium', 'maleate', 'fumarate',
         'tartrate', 'bitartrate', 'citrate', 'succinate', 'sulfate', 'phosphate', 'acetate', 'besylate', 'tosylate',
         'bromide', 'chloride', 'dihydrochloride', 'monohydrate', 'hydrobromide', 'malate', 'lactate', 'dimesylate',
         'disodium', 'meglumine', 'tromethamine', 'hemifumarate', 'anhydrous', 'dihydrate', 'trihydrate', 'free',
         'base', 'esylate', 'camsylate', 'xinafoate', 'propionate', 'dipropionate', 'valerate', 'gluconate'}

# CBER approvals verified for item #1 against FDA press releases (revision/item-01/code/06_r1q1_examples.py
# FDA_CHECK); drug -> (approval date, source). Pair ids are looked up from the drug's gene and indication below.
CBER = {
    'etuvetidigene autotemcel': ('WAS', 'D014923', '2025-12-09', 'FDA press release'),
    'marnetegragene autotemcel': ('ITGB2', 'D018370', '2026-03-26', 'FDA press release (accelerated approval)'),
}


def norm_name(s):
    s = re.sub(r'-[a-z]{4}$', '', s.strip().lower())            # biologic suffix, e.g. sotatercept-csrk
    w = re.sub(r'[^a-z0-9 ]', ' ', s).split()
    while len(w) > 1 and w[-1] in SALTS:
        w = w[:-1]
    return ' '.join(w)


def drugs_at_fda():
    """normalised ingredient -> {'first': yyyymmdd, 'apps': {app: first ORIG AP date}, 'brands': set}"""
    d = json.loads(DRUGSFDA.read_text())
    out = {}
    for a in d['results']:
        app = a['application_number']
        if not app.startswith(('NDA', 'BLA')):
            continue
        orig = [s['submission_status_date'] for s in a.get('submissions') or []
                if s.get('submission_type') == 'ORIG' and s.get('submission_status') == 'AP']
        if not orig:
            continue
        names = {norm_name(i.get('name', '')) for p in a.get('products') or [] for i in p.get('active_ingredients') or []}
        names |= {norm_name(n) for n in (a.get('openfda') or {}).get('generic_name', [])}
        brands = {p.get('brand_name') for p in a.get('products') or [] if p.get('brand_name')}
        for n in names:
            if not n or ' and ' in n or ',' in n:                     # skip combination products
                continue
            e = out.setdefault(n, {'first': '99999999', 'apps': {}, 'brands': set()})
            e['first'] = min(e['first'], min(orig))
            e['apps'][app] = min(orig)
            e['brands'] |= brands
    return out, d['meta']['last_updated']


def candidates(con, fda):
    drugs = pd.read_sql('SELECT molecule_chembl_id, pref_name FROM drugs', con)
    low = set(pd.read_sql('SELECT DISTINCT drug FROM drug_indications WHERE max_phase_for_ind IS NULL OR '
                          'max_phase_for_ind < 4', con).drug)
    m = {}
    for r in drugs.itertuples():
        n = norm_name(r.pref_name or '')
        if n in fda:
            m[r.molecule_chembl_id] = n
    return m, {c for c in m if c in low}


def apps():
    con = sqlite3.connect(SNAP if SNAP.exists() else OUT_DB)
    fda, _ = drugs_at_fda()
    matched, need = candidates(con, fda)
    a = sorted({x for c in need for x in fda[matched[c]]['apps']})
    (FDA_DIR / 'needed_apps.json').write_text(json.dumps(a))
    print(f'{len(matched)} layer drugs approved per Drugs@FDA; {len(need)} have a ChEMBL row below phase 4; '
          f'{len(a)} NDA/BLA applications -> {FDA_DIR / "needed_apps.json"}')


def mesh_terms(meshes):
    terms = defaultdict(set)
    with gzip.open(PROJECT / 'genetic_support-main' / 'data' / 'mesh_all_vocab.tsv.gz', 'rt') as f:
        next(f)
        for line in f:
            k, v = line.rstrip('\n').split('\t', 1)
            if k not in meshes:
                continue
            forms = {v}
            if ', ' in v and v.count(', ') == 1:                       # 'Glomerulonephritis, IGA' -> 'IGA Glomerulonephritis'
                a, b = v.split(', ')
                forms.add(f'{b} {a}')
            for t in forms:
                t = ' '.join(re.sub(r'[^a-z0-9]', ' ', t.lower()).split())
                if len(t) >= 4:
                    terms[t].add(k)
    return terms


# Label names the disease only as the patient population, not as what the drug treats (reviewed 2026-11-29).
POPULATION_ONLY = {('MOTIXAFORTIDE', 'D009101')}      # stem-cell mobilisation 'in patients with multiple myeloma'

NEG = re.compile(r"\bnot\s+(?:been\s+)?(?:indicated|established|shown|studied|recommended|approved|for\b)|"
                 r"\bhas not\b|\bhave not\b|\bwas not\b", re.I)


def clean_indications(text):
    """Indication text without 'Limitations of Use' and without negated sentences."""
    text = re.split(r'limitations?\s+of\s+use', text, flags=re.I)[0]
    sents = re.split(r'(?<=[.;])\s+', text)
    return ' '.join(x for x in sents if not NEG.search(x))


def label_meshes(text, terms, maxlen):
    """MeSH ids named in a label text; overlapping matches resolved longest-first."""
    toks = re.sub(r'[^a-z0-9]', ' ', text.lower()).split()
    hits = []
    for i in range(len(toks)):
        for n in range(min(maxlen, len(toks) - i), 0, -1):
            t = ' '.join(toks[i:i + n])
            if t in terms:
                neg = i > 0 and toks[i - 1] == 'non'                  # 'non' in front of the term, not part of it
                hits.append((n + neg, i - neg, t, neg))
                break
    taken, found = set(), {}
    for n, i, t, neg in sorted(hits, key=lambda h: (-h[0], h[1])):
        span = set(range(i, i + n))
        if span & taken:
            continue
        taken |= span
        if neg:                                                        # 'non-cystic fibrosis bronchiectasis'
            continue
        for m in terms[t]:
            found.setdefault(m, t)
    return found


def build():
    if not SNAP.exists():
        SNAP.parent.mkdir(parents=True, exist_ok=True)
        shutil.copy2(OUT_DB, SNAP)
        print(f'snapshot -> {SNAP}')
    tmp = OUT_DB.with_suffix('.sqlite.tmp')
    shutil.copy2(SNAP, tmp)                                            # always start from ChEMBL's values
    con = sqlite3.connect(tmp)
    fda, fda_date = drugs_at_fda()
    matched, need = candidates(con, fda)
    labels = json.loads((FDA_DIR / 'labels_subset.json').read_text())
    label_export = labels['export_date']

    drugs = pd.read_sql('SELECT * FROM drugs', con)
    inds = pd.read_sql('SELECT * FROM drug_indications', con)
    pd_ = pd.read_sql('SELECT * FROM pair_drugs', con)
    # match against every MeSH disease heading (trees C and F03), not only the layer's indications, so that a
    # specific phrase ('ovarian cancer') always beats its generic parent ('cancer' -> Neoplasms)
    disease_ids, depth = set(), {}
    for line in open(PROJECT / 'genetic_support-main' / 'data' / 'mesh_tree.tsv'):
        k, t = line.split()
        if t.startswith(('C', 'F03')):
            disease_ids.add(k)
            depth[k] = max(depth.get(k, 0), t.count('.') + 1)
    generic = {k for k, d in depth.items() if d <= 2}           # too broad to stand for one approval
    terms = mesh_terms(disease_ids | set(inds.mesh.dropna()) | set(pd_.ind_mesh.dropna()))
    maxlen = max(len(t.split()) for t in terms)

    # label text per drug (union over its NDA/BLA labels) -> named MeSH ids
    # Scope: only drugs whose approval ChEMBL has not recorded at all (drug-level max_phase < 4). For older drugs,
    # label text mixes indications with populations ('in adults with type 2 diabetes') and limitations, and a
    # 2026-11-29 review of a random sample found too many false upgrades; ChEMBL's indication phases are kept.
    chembl_phase = dict(zip(drugs.molecule_chembl_id, drugs.max_phase))
    lagging = {c for c in need if (chembl_phase.get(c) or 0) < 4}
    named, label_info = {}, {}
    for c in sorted(lagging):
        found, eff = {}, []
        for a in fda[matched[c]]['apps']:
            for res in labels['labels'].get(a, []):
                found.update({m: t for m, t in label_meshes(clean_indications(res['indications']), terms, maxlen).items()
                              if m not in found and m not in generic})
                eff.append(res['effective_time'])
        named[c] = found
        label_info[c] = max(eff) if eff else ''

    # drugs: FDA status
    drugs['fda_first_approval'] = drugs.molecule_chembl_id.map(
        lambda c: f"{fda[matched[c]]['first'][:4]}-{fda[matched[c]]['first'][4:6]}-{fda[matched[c]]['first'][6:]}" if c in matched else None)
    drugs['fda_applications'] = drugs.molecule_chembl_id.map(lambda c: ','.join(sorted(fda[matched[c]]['apps'])) if c in matched else None)
    drugs['fda_brands'] = drugs.molecule_chembl_id.map(lambda c: ', '.join(sorted(fda[matched[c]]['brands'])) if c in matched else None)
    drugs['chembl_max_phase'] = drugs.max_phase
    up_drug = drugs.molecule_chembl_id.isin(matched) & (drugs.max_phase.fillna(0) < 4)
    drugs.loc[drugs.molecule_chembl_id.isin(matched), 'max_phase'] = 4.0
    drugs['phase_source'] = 'ChEMBL'
    drugs.loc[up_drug, 'phase_source'] = 'FDA (Drugs@FDA)'

    def upgrade(df, mesh_col):
        df['chembl_max_phase_for_ind'] = df.max_phase_for_ind
        df['phase_source'] = 'ChEMBL'
        df['fda_note'] = None
        pname = dict(zip(drugs.molecule_chembl_id, drugs.pref_name))
        hit = [(c in named and m in named[c] and (p is None or pd.isna(p) or p < 4)
                and (pname.get(c), m) not in POPULATION_ONLY)
               for c, m, p in zip(df.drug, df[mesh_col], df.max_phase_for_ind)]
        hit = pd.Series(hit, index=df.index)
        df.loc[hit, 'max_phase_for_ind'] = 4.0
        df.loc[hit, 'phase_source'] = 'FDA label'
        df.loc[hit, 'fda_note'] = [f"label names '{named[c][m]}'; label effective {label_info[c][:4]}-{label_info[c][4:6]}-{label_info[c][6:8]}"
                                   for c, m in zip(df.loc[hit, 'drug'], df.loc[hit, mesh_col])]
        return int(hit.sum())

    n_ind = upgrade(inds, 'mesh')
    n_pd = upgrade(pd_, 'ind_mesh')

    # CBER pair-level events (only for pairs present in the graph)
    g = sqlite3.connect(f'file:{clin.GRAPH_DB}?mode=ro', uri=True)
    have = {r[0] for r in g.execute('SELECT uid FROM pairs')}
    ev = pd.DataFrame([dict(uid=f'{gene}-{mesh}', drug=name, approval_date=dt, source=src, centre='CBER')
                       for name, (gene, mesh, dt, src) in CBER.items() if f'{gene}-{mesh}' in have],
                      columns=['uid', 'drug', 'approval_date', 'source', 'centre'])

    # recompute pair summary
    pc = pd.read_sql('SELECT * FROM pair_clinical', con)
    pc['chembl_max_phase'] = pc.max_phase
    agg = pd_.groupby('uid').max_phase_for_ind.max()
    aggs = pd_[pd_.level == 'single'].groupby('uid').max_phase_for_ind.max()
    pc['max_phase'] = pc.uid.map(agg)
    pc['max_phase_single'] = pc.uid.map(aggs)
    pc['fda_upgraded'] = (pc.max_phase.fillna(0) > pc.chembl_max_phase.fillna(0)).astype(int)

    for name, df in (('drugs', drugs), ('drug_indications', inds), ('pair_drugs', pd_), ('pair_clinical', pc),
                     ('fda_pair_events', ev)):
        df.to_sql(name, con, index=False, if_exists='replace')
    meta = dict(con.execute('SELECT key, value FROM meta').fetchall())
    meta.update({'fda_source': 'Drugs@FDA and FDA labels (openFDA); CBER gene therapies from FDA press releases',
                 'fda_data_date': fda_date, 'fda_label_export_date': label_export,
                 'fda_rule': "a ChEMBL drug-indication is shown as approved when Drugs@FDA lists an approved NDA/BLA "
                             "for the drug and its label's indications section names that indication",
                 'licence': meta.get('licence', '') + ' FDA data: public domain (U.S. FDA, openFDA).',
                 'fda_overlay_by': 'result-query-openai/revision/item-04/code/05_fda_overlay.py',
                 'fda_overlay_at': time.strftime('%Y-%m-%d %H:%M:%S')})
    con.execute('DELETE FROM meta')
    con.executemany('INSERT INTO meta VALUES (?, ?)', meta.items())
    for sql in ['CREATE UNIQUE INDEX ix_drugs ON drugs(molecule_chembl_id)',
                'CREATE INDEX ix_di_drug ON drug_indications(drug)', 'CREATE INDEX ix_di_mesh ON drug_indications(mesh)',
                'CREATE UNIQUE INDEX ix_di_id ON drug_indications(drugind_id)',
                'CREATE INDEX ix_pd_uid ON pair_drugs(uid, drugind_id)', 'CREATE INDEX ix_pd_drug ON pair_drugs(drug)',
                'CREATE INDEX ix_pd_mesh ON pair_drugs(mesh)', 'CREATE UNIQUE INDEX ix_pc ON pair_clinical(uid)',
                'CREATE INDEX ix_fe_uid ON fda_pair_events(uid)']:
        con.execute(sql)
    con.commit()
    con.close()
    shutil.move(tmp, OUT_DB)

    rows = pd_[pd_.phase_source == 'FDA label'].merge(drugs[['molecule_chembl_id', 'pref_name', 'fda_first_approval']],
                                                     left_on='drug', right_on='molecule_chembl_id')
    rep = [f'# FDA overlay ({time.strftime("%Y-%m-%d")})', '',
           f'Drugs@FDA export {fda_date}. Layer drugs with an approved NDA/BLA: {len(matched)} '
           f'({int(up_drug.sum())} were below phase 4 in ChEMBL). Labels read for those {len(lagging)} drugs.',
           f'Upgraded to approved: {n_ind} ChEMBL drug-indication rows; {n_pd} pair-drug rows; '
           f'{int(pc.fda_upgraded.sum())} pairs whose highest phase changed. CBER pair events: {len(ev)}.', '',
           '## All upgraded drug-indication rows', '',
           inds[inds.phase_source == 'FDA label'].merge(drugs[['molecule_chembl_id', 'pref_name', 'fda_first_approval']],
                left_on='drug', right_on='molecule_chembl_id')[['pref_name', 'name', 'chembl_max_phase_for_ind',
                'fda_first_approval', 'fda_note']].sort_values(['fda_first_approval', 'pref_name']).to_markdown(index=False),
           '', '## Pair-drug rows upgraded', '',
           rows[['uid', 'pref_name', 'ind_name', 'chembl_max_phase_for_ind',
                                                          'fda_first_approval', 'fda_note']]
           .sort_values('fda_first_approval').to_markdown(index=False)]
    (ITEM / 'results' / 'FDA_OVERLAY.md').write_text('\n'.join(rep))
    rows.to_csv(ITEM / 'results' / 'fda_overlay_rows.tsv', sep='\t', index=False)
    print('\n'.join(rep[:5]))


if __name__ == '__main__':
    stage = sys.argv[1] if len(sys.argv) > 1 else 'build'
    {'apps': apps, 'build': build}[stage]()
