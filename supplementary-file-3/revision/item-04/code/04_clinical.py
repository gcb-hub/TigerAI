"""Item #4, step 4: clinical layer (ChEMBL + ClinicalTrials.gov) for the Obsidian vault. Display only.

This is an OUTCOME layer: what happened to drugs acting on each target. GPT-5 never saw it (trial and drug sources
were excluded from the prompt), and nothing here feeds a score, the independent check or any RS calculation. It is
written to a separate file, so the evidence graph itself is unchanged:

    GCBHub-V2/evidence-graph/clinical_layer.sqlite      (delete it, or build the vault with --no-clinical, to revert)

Chain (every link is a database record, nothing is inferred by a model):

    gene --HGNC UniProt--> ChEMBL target (single protein, complex or group) --ChEMBL mechanism--> drug (parent molecule)
         --ChEMBL drug_indication (MeSH, max phase)--> indication --ChEMBL indication_refs--> ClinicalTrials.gov trial

A drug indication is matched to a pair when its MeSH id equals the pair's MeSH (exact) or Minikel's MeSH
similarity is >= 0.8 (similar), the same rule as the independent check. Only trials ChEMBL cites for a matched
drug-indication are fetched from ClinicalTrials.gov.

Stages:
    fetch   network, cached in revision/item-04/cache/clinical_http_cache.sqlite (re-runs are free and offline)
    build   offline: writes clinical_layer.sqlite and results/CLINICAL.md (+ TSVs)

Run: revision/item-03/.venv/bin/python revision/item-04/code/04_clinical.py [fetch|build|all]
Licences: ChEMBL CC BY-SA 3.0 (attribution + share-alike); ClinicalTrials.gov data from the U.S. NLM.
"""
import json
import os
import sqlite3
import sys
import time
from collections import Counter, defaultdict
from pathlib import Path

import pandas as pd
import requests

HERE = Path(__file__).resolve().parent
ITEM = HERE.parent
sys.path.insert(0, str(ITEM.parent / 'item-03' / 'code'))
from common import GeneIndex, load_mesh, load_similarity  # noqa: E402

GCB = Path('../GCBHub-V2/evidence-graph')
GRAPH_DB = GCB / 'evidence_graph.sqlite'
OUT_DB = GCB / 'clinical_layer.sqlite'
CACHE_DB = ITEM / 'cache' / 'clinical_http_cache.sqlite'
RES = ITEM / 'results'

CHEMBL = 'https://www.ebi.ac.uk/chembl/api/data'
CTGOV = 'https://clinicaltrials.gov/api/v2'
SIM_CUTOFF = 0.8
BATCH = 40
CT_FIELDS = ('NCTId,BriefTitle,OverallStatus,Phase,StudyType,StartDate,PrimaryCompletionDate,CompletionDate,'
             'StudyFirstPostDate,EnrollmentCount,WhyStopped,HasResults,Condition,ConditionMeshTerm,ConditionMeshId,'
             'InterventionName,InterventionType,LeadSponsorName,LeadSponsorClass')

# How directly a drug's ChEMBL target names the gene.
TARGET_LEVEL = {
    'SINGLE PROTEIN': 'single', 'PROTEIN COMPLEX': 'complex', 'CHIMERIC PROTEIN': 'complex',
    'PROTEIN-PROTEIN INTERACTION': 'complex', 'PROTEIN COMPLEX GROUP': 'group', 'PROTEIN FAMILY': 'group',
    'SELECTIVITY GROUP': 'group',
}
LEVEL_RANK = {'single': 0, 'complex': 1, 'group': 2}


# --------------------------------------------------------------------------- HTTP (own cache, never item-03's)
class Http:
    def __init__(self):
        CACHE_DB.parent.mkdir(exist_ok=True)
        self.db = sqlite3.connect(CACHE_DB)
        self.db.execute('CREATE TABLE IF NOT EXISTS cache (source TEXT, key TEXT, status INTEGER, body TEXT, '
                        'fetched_at TEXT, PRIMARY KEY (source, key))')
        self.s = requests.Session()
        self.s.headers['User-Agent'] = 'tigerai-evidence-graph/0.1 (academic research client)'
        self.last = 0.0
        self.n_net = 0

    def get(self, source, key, url, params=None, offline=False):
        r = self.db.execute('SELECT status, body FROM cache WHERE source=? AND key=?', (source, key)).fetchone()
        if r:
            return json.loads(r[1]) if r[0] == 200 else None
        if offline:
            raise RuntimeError(f'not cached ({source} {key}); run the fetch stage first')
        for attempt in range(6):
            dt = time.time() - self.last
            if dt < 0.25:
                time.sleep(0.25 - dt)
            self.last = time.time()
            try:
                resp = self.s.get(url, params=params, timeout=90)
            except requests.RequestException:
                time.sleep(2 ** attempt)
                continue
            self.n_net += 1
            if resp.status_code == 200 or resp.status_code == 404:
                self.db.execute('INSERT OR REPLACE INTO cache VALUES (?,?,?,?,?)',
                                (source, key, resp.status_code, resp.text, time.strftime('%Y-%m-%dT%H:%M:%S')))
                self.db.commit()
                return resp.json() if resp.status_code == 200 else None
            time.sleep(2 ** attempt)
        raise RuntimeError(f'failed after retries: {url} {params}')


# Ids requested for the benchmark pairs, per resource. Requests are batched, so adding the post-cutoff pairs would
# shift every batch and refetch everything; instead the benchmark ids keep their original (cached) batches and only
# the new ids are fetched, in batches of their own. Filled by collect() from the cache before anything else.
BASE = {}
RECORD_BASE = False


def _chunks(ids, size, base_key):
    ids = sorted(set(ids))
    if RECORD_BASE:
        BASE[base_key] = set(ids)
    base = BASE.get(base_key, set())
    a = [i for i in ids if i in base]
    b = [i for i in ids if i not in base]
    return [a[i:i + size] for i in range(0, len(a), size)] + [b[i:i + size] for i in range(0, len(b), size)]


def chembl_all(http, resource, key_field, ids, extra=None, offline=False):
    """All records of a ChEMBL resource for a list of ids (batched __in filter, paginated)."""
    out = []
    chunks = _chunks(ids, BATCH, resource)
    ids = sorted(set(ids))
    for n_chunk, chunk in enumerate(chunks):
        i = n_chunk * BATCH
        offset = 0
        while True:
            params = {f'{key_field}__in': ','.join(chunk), 'limit': 1000, 'offset': offset, **(extra or {})}
            key = json.dumps(params, sort_keys=True)
            d = http.get(f'chembl:{resource}', key, f'{CHEMBL}/{resource}.json', params, offline)
            if d is None:
                break
            plural = [k for k in d if k != 'page_meta'][0]
            out += d[plural]
            if not d['page_meta']['next']:
                break
            offset += 1000
        if not offline and (i // BATCH) % 10 == 0:
            print(f'  {resource}: {min(i + BATCH, len(ids))}/{len(ids)} ids, {len(out):,} rows, {http.n_net} requests',
                  flush=True)
    return out


def targets_for_accessions(http, accs, offline=False):
    out = {}
    for n, acc in enumerate(sorted(accs), 1):
        params = {'target_components__accession': acc, 'limit': 1000}
        d = http.get('chembl:target', acc, f'{CHEMBL}/target.json', params, offline)
        out[acc] = (d or {}).get('targets', [])
        if not offline and n % 200 == 0:
            print(f'  targets: {n}/{len(accs)} accessions, {http.n_net} requests', flush=True)
    return out


def ctgov_studies(http, ncts, offline=False):
    out = []
    ncts = sorted(set(ncts))
    for n_chunk, chunk in enumerate(_chunks(ncts, 100, 'ctgov')):
        i = n_chunk * 100
        params = {'filter.ids': ','.join(chunk), 'pageSize': 1000, 'fields': CT_FIELDS}
        d = http.get('ctgov:studies', ','.join(chunk), f'{CTGOV}/studies', params, offline)
        out += (d or {}).get('studies', [])
        if not offline and (i // 100) % 20 == 0:
            print(f'  trials: {min(i + 100, len(ncts))}/{len(ncts)}, {http.n_net} requests', flush=True)
    return out


# --------------------------------------------------------------------------- inputs
def load_pairs(pair_set=None):
    con = sqlite3.connect(f'file:{GRAPH_DB}?mode=ro&immutable=1', uri=True)
    pairs = pd.read_sql('SELECT uid, target, mesh, indication, ICES, verdict, phase, year_launch, pair_set FROM pairs',
                        con)
    if pair_set:
        pairs = pairs[pairs.pair_set == pair_set].reset_index(drop=True)
    con.close()
    return pairs


def gene_accessions(symbols):
    gi = GeneIndex()
    out, missing = {}, []
    for s in symbols:
        rec = gi.rec.get(s)
        if rec is None:
            alias = gi.by_alias.get(s.upper(), set())
            rec = gi.rec.get(next(iter(alias))) if len(alias) == 1 else None
        accs = [a for a in (rec or {}).get('uniprot_ids', '').split('|') if a]
        if accs:
            out[s] = accs
        else:
            missing.append(s)
    return out, missing


def collect(http, offline):
    """Everything from ChEMBL and ClinicalTrials.gov that the build needs (from cache when offline)."""
    global RECORD_BASE
    if not BASE:
        print('benchmark pairs first (cache only), to keep their request batches:')
        RECORD_BASE = True
        try:
            d = _collect(http, True, 'benchmark')
            pair_drugs, _ = match_pairs(d)
            _chunks({n for s in pair_drugs.nct_ids for n in s.split(',') if n}, 100, 'ctgov')
        finally:
            RECORD_BASE = False
        print('all pairs:')
    return _collect(http, offline)


def _collect(http, offline, pair_set=None):
    pairs = load_pairs(pair_set)
    symbols = sorted(pairs.target.unique())
    acc_of, no_acc = gene_accessions(symbols)
    print(f'{len(symbols)} genes, {len(acc_of)} with UniProt ids ({len(no_acc)} without)')
    status = http.get('chembl:status', 'status', f'{CHEMBL}/status.json', None, offline)
    ct_version = http.get('ctgov:version', 'version', f'{CTGOV}/version', None, offline)

    all_accs = sorted({a for v in acc_of.values() for a in v})
    tg = targets_for_accessions(http, all_accs, offline)
    targets = {}
    for acc, ts in tg.items():
        for t in ts:
            if t.get('organism') != 'Homo sapiens' or t['target_type'] not in TARGET_LEVEL:
                continue
            targets[t['target_chembl_id']] = t
    print(f'{len(targets):,} human ChEMBL targets contain these genes')

    mechs = chembl_all(http, 'mechanism', 'target_chembl_id', list(targets), offline=offline)
    print(f'{len(mechs):,} mechanisms')
    parents = sorted({m['parent_molecule_chembl_id'] or m['molecule_chembl_id'] for m in mechs if m['molecule_chembl_id']})
    mols = chembl_all(http, 'molecule', 'molecule_chembl_id', parents, offline=offline,
                      extra={'only': 'molecule_chembl_id,pref_name,molecule_type,max_phase,first_approval,'
                                     'withdrawn_flag,black_box_warning'})
    inds = chembl_all(http, 'drug_indication', 'parent_molecule_chembl_id', parents, offline=offline)
    print(f'{len(parents):,} drugs, {len(inds):,} drug indications')
    return dict(pairs=pairs, acc_of=acc_of, no_acc=no_acc, status=status, ct_version=ct_version, targets=targets,
                mechs=mechs, mols=mols, inds=inds)


def phase_num(x):
    try:
        return float(x)
    except (TypeError, ValueError):
        return None


def nct_ids(ind):
    out = []
    for r in ind.get('indication_refs') or []:
        if r.get('ref_type') == 'ClinicalTrials':
            out += [x.strip() for x in str(r.get('ref_id') or '').replace(';', ',').split(',')
                    if x.strip().upper().startswith('NCT')]
    return sorted(set(x.upper() for x in out))


def match_pairs(d):
    """pair x drug x drug-indication rows where the drug acts on the gene and the indication matches the pair."""
    pairs = d['pairs']
    acc_gene = defaultdict(set)
    for s, accs in d['acc_of'].items():
        for a in accs:
            acc_gene[a].add(s)
    target_genes = {}
    for tid, t in d['targets'].items():
        comps = [c for c in t.get('target_components') or [] if c.get('accession')]
        target_genes[tid] = (sorted({g for c in comps for g in acc_gene.get(c['accession'], ())}), len(comps))

    drug_gene = {}       # (drug, gene) -> best mechanism row (most direct target level first)
    for m in d['mechs']:
        drug = m['parent_molecule_chembl_id'] or m['molecule_chembl_id']
        t = d['targets'].get(m['target_chembl_id'])
        if not drug or t is None:
            continue
        genes, n_comp = target_genes[m['target_chembl_id']]
        level = TARGET_LEVEL[t['target_type']]
        for g in genes:
            row = dict(drug=drug, gene=g, target_chembl_id=t['target_chembl_id'], target_name=t['pref_name'],
                       target_type=t['target_type'], level=level, n_components=n_comp,
                       action_type=m.get('action_type'), mechanism=m.get('mechanism_of_action'),
                       direct_interaction=m.get('direct_interaction'), disease_efficacy=m.get('disease_efficacy'))
            k = (drug, g)
            if k not in drug_gene or LEVEL_RANK[level] < LEVEL_RANK[drug_gene[k]['level']]:
                drug_gene[k] = row
    gene_drugs = defaultdict(list)
    for (drug, g), row in drug_gene.items():
        gene_drugs[g].append(row)

    ind_by_drug = defaultdict(list)
    for i in d['inds']:
        if i.get('mesh_id'):
            ind_by_drug[i['parent_molecule_chembl_id']].append(i)

    sim = load_similarity(pairs.mesh.unique())
    rows = []
    for p in pairs.itertuples():
        for dg in gene_drugs.get(p.target, ()):
            for i in ind_by_drug.get(dg['drug'], ()):
                s = sim.get((p.mesh, i['mesh_id']))
                if i['mesh_id'] == p.mesh:
                    s, match = 1.0, 'exact'
                elif s is not None and s >= SIM_CUTOFF:
                    match = 'similar'
                else:
                    continue
                rows.append(dict(uid=p.uid, gene=p.target, mesh=p.mesh, drug=dg['drug'], drugind_id=i['drugind_id'],
                                 ind_mesh=i['mesh_id'], ind_name=i['mesh_heading'], match=match, sim=round(s, 3),
                                 max_phase_for_ind=phase_num(i['max_phase_for_ind']), level=dg['level'],
                                 target_chembl_id=dg['target_chembl_id'], target_name=dg['target_name'],
                                 action_type=dg['action_type'], mechanism=dg['mechanism'],
                                 nct_ids=','.join(nct_ids(i))))
    return pd.DataFrame(rows), pd.DataFrame(list(drug_gene.values()))


def fetch():
    http = Http()
    d = collect(http, offline=False)
    pair_drugs, _ = match_pairs(d)
    ncts = sorted({n for s in pair_drugs.nct_ids for n in s.split(',') if n})
    print(f'{len(pair_drugs):,} pair-drug-indication matches cite {len(ncts):,} trials')
    ctgov_studies(http, ncts)
    print(f'fetch done ({http.n_net} network requests this run)')


# --------------------------------------------------------------------------- build
def trial_row(s):
    ps, ds = s.get('protocolSection', {}), s.get('derivedSection', {})
    idm, st = ps.get('identificationModule', {}), ps.get('statusModule', {})
    des, sp = ps.get('designModule', {}), ps.get('sponsorCollaboratorsModule', {})
    arms = ps.get('armsInterventionsModule', {}).get('interventions') or []
    return dict(
        nct_id=idm.get('nctId'), title=idm.get('briefTitle'), status=st.get('overallStatus'),
        phases=','.join(des.get('phases') or []), study_type=des.get('studyType'),
        start_date=(st.get('startDateStruct') or {}).get('date'),
        primary_completion=(st.get('primaryCompletionDateStruct') or {}).get('date'),
        completion=(st.get('completionDateStruct') or {}).get('date'),
        first_posted=(st.get('studyFirstPostDateStruct') or {}).get('date'),
        enrollment=(des.get('enrollmentInfo') or {}).get('count'), why_stopped=st.get('whyStopped'),
        has_results=int(bool(s.get('hasResults'))),
        conditions=json.dumps(ps.get('conditionsModule', {}).get('conditions') or [], ensure_ascii=False),
        condition_mesh=json.dumps([[m.get('id'), m.get('term')] for m in
                                   (ds.get('conditionBrowseModule') or {}).get('meshes') or []], ensure_ascii=False),
        interventions=json.dumps([[a.get('type'), a.get('name')] for a in arms], ensure_ascii=False),
        sponsor=(sp.get('leadSponsor') or {}).get('name'), sponsor_class=(sp.get('leadSponsor') or {}).get('class'),
    )


def build():
    http = Http()
    d = collect(http, offline=True)
    pair_drugs, drug_gene = match_pairs(d)
    ncts = sorted({n for s in pair_drugs.nct_ids for n in s.split(',') if n})
    trials = pd.DataFrame([trial_row(s) for s in ctgov_studies(http, ncts, offline=True)])
    trials = trials.dropna(subset=['nct_id']).drop_duplicates('nct_id')   # alias ids return the merged study
    d['n_nct_cited'], d['n_nct_unresolved'] = len(ncts), len(set(ncts) - set(trials.nct_id))

    mols = pd.DataFrame(d['mols']).drop_duplicates('molecule_chembl_id')
    mols['max_phase'] = mols.max_phase.map(phase_num)
    mols['withdrawn_flag'] = mols.withdrawn_flag.astype(bool).astype(int)
    used = set(drug_gene.drug)
    inds = pd.DataFrame([dict(drugind_id=i['drugind_id'], drug=i['parent_molecule_chembl_id'], mesh=i['mesh_id'],
                              name=i['mesh_heading'], efo_id=i['efo_id'], efo_term=i['efo_term'],
                              max_phase_for_ind=phase_num(i['max_phase_for_ind']), nct_ids=','.join(nct_ids(i)),
                              n_trials=len(nct_ids(i)))
                         for i in d['inds'] if i['parent_molecule_chembl_id'] in used]).drop_duplicates('drugind_id')
    targets = pd.DataFrame([dict(target_chembl_id=t['target_chembl_id'], name=t['pref_name'],
                                 target_type=t['target_type'], level=TARGET_LEVEL[t['target_type']],
                                 n_components=len(t.get('target_components') or []))
                            for t in d['targets'].values()])

    pair_trials = []
    for r in pair_drugs.itertuples():
        for n in filter(None, r.nct_ids.split(',')):
            pair_trials.append(dict(uid=r.uid, nct_id=n, drug=r.drug, drugind_id=r.drugind_id))
    pair_trials = pd.DataFrame(pair_trials, columns=['uid', 'nct_id', 'drug', 'drugind_id']).drop_duplicates()
    pair_trials = pair_trials[pair_trials.nct_id.isin(set(trials.nct_id))] if len(trials) else pair_trials

    # Per-pair summary (most direct attribution first).
    pairs = d['pairs']
    summ = []
    g = pair_drugs.groupby('uid') if len(pair_drugs) else {}
    ntr = pair_trials.groupby('uid').nct_id.nunique().to_dict() if len(pair_trials) else {}
    for p in pairs.itertuples():
        if p.uid not in getattr(g, 'groups', {}):
            continue
        x = g.get_group(p.uid)
        sx = x[x.level == 'single']
        summ.append(dict(uid=p.uid, n_drugs=x.drug.nunique(), n_drugs_single=sx.drug.nunique(),
                         max_phase=x.max_phase_for_ind.max(),
                         max_phase_single=sx.max_phase_for_ind.max() if len(sx) else None,
                         best_level=min(x.level, key=LEVEL_RANK.get), any_exact=int((x.match == 'exact').any()),
                         n_trials=int(ntr.get(p.uid, 0))))
    summ = pd.DataFrame(summ)

    meta = {
        'built_at': time.strftime('%Y-%m-%d %H:%M:%S'),
        'chembl_version': (d['status'] or {}).get('chembl_db_version'),
        'chembl_release_date': (d['status'] or {}).get('chembl_release_date'),
        'ctgov_api_version': (d['ct_version'] or {}).get('apiVersion'),
        'ctgov_data_timestamp': (d['ct_version'] or {}).get('dataTimestamp'),
        'match_rule': f'ChEMBL indication MeSH == pair MeSH, or Minikel MeSH similarity >= {SIM_CUTOFF}',
        'role': 'Outcome layer, display only. Not seen by the model; not used by any score or analysis.',
        'licence': 'ChEMBL: CC BY-SA 3.0. ClinicalTrials.gov: U.S. National Library of Medicine.',
        'built_by': 'result-query-openai/revision/item-04/code/04_clinical.py',
    }

    tmp = OUT_DB.with_suffix('.sqlite.tmp')
    if tmp.exists():
        tmp.unlink()
    con = sqlite3.connect(tmp)
    pd.DataFrame(list(meta.items()), columns=['key', 'value']).to_sql('meta', con, index=False)
    targets.to_sql('targets', con, index=False)
    drug_gene.to_sql('drug_gene', con, index=False)
    mols.to_sql('drugs', con, index=False)
    inds.to_sql('drug_indications', con, index=False)
    pair_drugs.to_sql('pair_drugs', con, index=False)
    summ.to_sql('pair_clinical', con, index=False)
    trials.to_sql('trials', con, index=False)
    pair_trials.to_sql('pair_trials', con, index=False)
    for sql in ['CREATE INDEX ix_dg_gene ON drug_gene(gene)', 'CREATE INDEX ix_dg_drug ON drug_gene(drug)',
                'CREATE UNIQUE INDEX ix_drugs ON drugs(molecule_chembl_id)',
                'CREATE INDEX ix_di_drug ON drug_indications(drug)', 'CREATE INDEX ix_di_mesh ON drug_indications(mesh)',
                'CREATE UNIQUE INDEX ix_di_id ON drug_indications(drugind_id)',
                'CREATE INDEX ix_pd_uid ON pair_drugs(uid, drugind_id)', 'CREATE INDEX ix_pd_drug ON pair_drugs(drug)',
                'CREATE INDEX ix_pd_mesh ON pair_drugs(mesh)',
                'CREATE UNIQUE INDEX ix_pc ON pair_clinical(uid)', 'CREATE UNIQUE INDEX ix_tr ON trials(nct_id)',
                'CREATE INDEX ix_pt_uid ON pair_trials(uid)', 'CREATE INDEX ix_pt_nct ON pair_trials(nct_id)']:
        con.execute(sql)
    con.commit()
    con.close()
    os.replace(tmp, OUT_DB)
    print(f'wrote {OUT_DB} ({OUT_DB.stat().st_size / 1e6:.1f} MB)')
    report(d, pairs, pair_drugs, summ, trials, drug_gene, meta)


def report(d, pairs, pair_drugs, summ, trials, drug_gene, meta):
    RES.mkdir(exist_ok=True)
    pair_drugs.to_csv(RES / 'clinical_pair_drugs.tsv', sep='\t', index=False)
    summ.to_csv(RES / 'clinical_pair_summary.tsv', sep='\t', index=False)
    m = pairs.merge(summ, on='uid', how='left')
    m['chembl'] = m.max_phase.map(lambda v: 'none' if pd.isna(v) else ('approved (4)' if v >= 4 else
                                  f'phase {int(v)}' if v >= 1 else 'early/unknown (<1)'))
    m['chembl_single'] = m.max_phase_single.map(lambda v: 'none' if pd.isna(v) else ('approved (4)' if v >= 4 else
                                                f'phase {int(v)}' if v >= 1 else 'early/unknown (<1)'))
    order = ['none', 'early/unknown (<1)', 'phase 1', 'phase 2', 'phase 3', 'approved (4)']
    ct = pd.crosstab(m.phase, m.chembl).reindex(columns=[c for c in order if c in set(m.chembl)])
    ct1 = pd.crosstab(m.phase, m.chembl_single).reindex(columns=[c for c in order if c in set(m.chembl_single)])
    lev = Counter(summ.best_level) if len(summ) else Counter()
    st = Counter(trials.status) if len(trials) else Counter()
    why = int(trials.why_stopped.notna().sum()) if len(trials) else 0
    launched = m[m.phase == 'Launched']
    L = ['# Item #4: clinical layer (ChEMBL + ClinicalTrials.gov) — display only', '',
         f"Built {meta['built_at']} · {meta['chembl_version']} ({meta['chembl_release_date']}) · ClinicalTrials.gov API "
         f"{meta['ctgov_api_version']}, data {meta['ctgov_data_timestamp']}.", '',
         '> Outcome layer for the Obsidian vault only. GPT-5 never saw it; it feeds no score, no independent check and',
         '> no RS. The tables below are a coverage / consistency check against Citeline, not an analysis.', '',
         '## Coverage', '',
         f"- Genes: {len(d['acc_of'])}/{len(pairs.target.unique())} mapped to UniProt "
         f"({', '.join(d['no_acc'][:10]) or 'none'} unmapped); {drug_gene.gene.nunique() if len(drug_gene) else 0} "
         f"have at least one ChEMBL drug mechanism; {drug_gene.drug.nunique() if len(drug_gene) else 0} drugs.",
         f"- Pairs with a ChEMBL drug at the indication (exact or MeSH sim ≥ {SIM_CUTOFF}): {len(summ):,} of "
         f"{len(pairs):,}; via a single-protein target {int((summ.n_drugs_single > 0).sum()) if len(summ) else 0:,}.",
         f"- Most direct attribution per pair: single protein {lev.get('single', 0):,} · protein complex "
         f"{lev.get('complex', 0):,} · complex group / family {lev.get('group', 0):,}.",
         f"- Launched pairs (Citeline) with a ChEMBL drug at the indication: "
         f"{int(launched.max_phase.notna().sum())}/{len(launched)}; with an approved (phase 4) one: "
         f"{int((launched.max_phase >= 4).sum())}.",
         f"- Trials cited by ChEMBL for matched drug-indications: {len(trials):,} (status: "
         f"{', '.join(f'{k} {v:,}' for k, v in st.most_common(6))}); {why:,} give a reason for stopping. "
         f"{d['n_nct_unresolved']:,} of {d['n_nct_cited']:,} NCT ids cited by ChEMBL did not resolve (withdrawn or "
         f"merged records).", '',
         '## Citeline highest phase vs ChEMBL max phase at the indication (any target level)', '',
         ct.to_markdown(), '', '## Same, single-protein targets only', '', ct1.to_markdown(), '',
         'Disagreements are expected: Citeline tracks programmes (incl. discontinued and non-registered), ChEMBL '
         'records drug–indication pairs from labels and trial registries, complex/group targets attribute a drug to '
         'every subunit, and MeSH similarity ≥ 0.8 admits related indications. Citeline remains the outcome of record.',
         '']
    (RES / 'CLINICAL.md').write_text('\n'.join(L))
    print('\n'.join(L[:20]))


if __name__ == '__main__':
    stage = sys.argv[1] if len(sys.argv) > 1 else 'all'
    if stage in ('fetch', 'all'):
        fetch()
    if stage in ('build', 'all'):
        build()
