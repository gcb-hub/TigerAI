"""Build the public release of the 19,841 GPT-5 TigerAI assessments (R1Q1, R1Q2, R2Q3, R2Q4, R2Q5).

Outputs (revision/release/out/tigerai_assessments_<DATE>/):
  assessments.tsv  one row per assessment (benchmark: streaming + Batch run; post-cutoff: one run)
  claims.tsv       one row per claim, with the claim-agent label
  citations.tsv    one row per citation, with the verification action
  README.md        data dictionary
Also writes tigerai_raw_outputs_<DATE>/ (symlinks to the raw API responses) for zipping.

Development outcomes (Citeline) are NOT included; benchmark outcomes are public in Minikel et al.'s repository.
"""
import csv, json, os, re, sys, datetime, collections
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
DATE = sys.argv[1] if len(sys.argv) > 1 else datetime.date.today().strftime('%Y%m%d')
OUT = ROOT / f'revision/release/out/tigerai_assessments_{DATE}'
RAW = ROOT / f'revision/release/out/tigerai_raw_outputs_{DATE}'
I3 = ROOT / 'revision/item-03'
csv.field_size_limit(10**9)


def tsv(p):
    with open(p, newline='', encoding='utf-8') as f:
        return list(csv.DictReader(f, delimiter='\t'))


def write(p, rows, cols):
    with open(p, 'w', newline='', encoding='utf-8') as f:
        w = csv.DictWriter(f, cols, delimiter='\t', extrasaction='ignore', lineterminator='\n')
        w.writeheader()
        for r in rows:
            w.writerow(r)


def answer(path):
    d = json.loads(Path(path).read_text())
    resp = d.get('response', {})
    txt = None
    for o in resp.get('output', []) or []:
        for c in o.get('content', []) or []:
            if c.get('type') == 'output_text':
                txt = c.get('text')
    created = resp.get('created_at')
    qdate = datetime.datetime.utcfromtimestamp(float(created)).strftime('%Y-%m-%d') if created else ''
    return resp.get('model', ''), qdate


# ------------------------------------------------------------------ pair sets
bench = {r['uid']: r for r in tsv(ROOT / 'revision/item-07/results/setdiff_pairs_13k.tsv')}
post = {r['uid']: r for r in tsv(ROOT / 'revision/item-05/results/compiled/post_cutoff_compiled.tsv')}
post_sd = {r['uid']: r for r in tsv(ROOT / 'revision/item-07/results/setdiff_pairs_postcutoff.tsv')}
flips = {r['pair']: r for r in tsv(I3 / 'results/flips/pairs.tsv')}
assert len(bench) == 13022 and len(post) == 6819 and not (bench.keys() & post.keys())

CAT = {'A somatic cancer-driver evidence': 'Somatic',
       'B germline, confirmed at the indication': 'Germline, confirmed at the indication',
       'C germline, related trait only': 'Germline, related trait only',
       'D germline, unconfirmed': 'Germline, unconfirmed',
       'E non-genetic (HGC < 3)': 'Non-genetic'}
PHASES = ('Phase I Clinical Trial', 'Phase I/II Clinical Trial', 'Phase II Clinical Trial',
          'Phase II/III Clinical Trial', 'Phase III Clinical Trial')


def post_group(r):
    if r['oot_label'] in ('0.0', '1.0'):
        return 'validation'
    if r['Current Development Status'] == 'active' and r['Highest Status Reached'] in PHASES:
        return 'in_development'
    return 'other'


# ------------------------------------------------------------------ verification tables
outs, claims_txt, claims_cl, refs = {}, {}, [], []
for res, label in ((I3 / 'results', 'benchmark'), (I3 / 'results_postcutoff', 'post_cutoff')):
    for r in tsv(res / 'outputs.tsv'):
        outs[(r['pair'], r['run'])] = dict(r)
    for r in tsv(res / 'clean/outputs_clean.tsv'):
        outs[(r['pair'], r['run'])].update({'c_' + k: v for k, v in r.items()})
    for r in tsv(res / 'claims.tsv'):
        claims_txt[r['claim_id']] = r
    claims_cl += tsv(res / 'clean/claims_clean.tsv')
    refs += tsv(res / 'clean/refs_clean.tsv')

ACTION = {'keep': 'verified', 'repair': 'repaired', 'flag': 'flagged', 'remove': 'removed'}

# ------------------------------------------------------------------ assessments
rows = []
RAW.mkdir(parents=True, exist_ok=True)
for (pair, run), o in sorted(outs.items()):
    is_b = pair in bench
    if is_b:
        b = bench[pair]
        api = 'streaming' if run == 'stream' else 'batch'
        src = ROOT / ('result/pooled' if run == 'stream' else 'result/batch') / f'{pair}.json'
        gene, mesh, term = b['gene'], b['indication_mesh_id'], b['indication_mesh_term']
        human = b['group'] in ('BOTH', 'HUMAN_ONLY')
        gpt_only = b['group'] == 'GPT_ONLY'
        cat = CAT.get(b['category'], '') if gpt_only else ''
        border = flips[pair]['cls'] == 'flip'
        primary = run == 'stream'
        group = ''
    else:
        p = post[pair]
        api = 'streaming' if p['gpt5_source'] == 'streaming_2025' else 'batch'
        src = Path(p['gpt5_file'])
        gene, mesh, term = p['gene'], p['indication_mesh_id'], p['indication_mesh_term']
        human = p['human_supported'] == 'True'
        group = post_group(p)
        sd = post_sd.get(pair)
        gpt_only = bool(sd) and sd['group'] == 'GPT_ONLY'
        cat = CAT.get(sd['category'], '') if gpt_only else ''
        border = ''
        primary = True
    model, qdate = answer(src)
    rawname = f"{'benchmark' if is_b else 'post_cutoff'}/{api}/{pair}.json"
    (RAW / rawname).parent.mkdir(parents=True, exist_ok=True)
    if not (RAW / rawname).exists():
        os.symlink(src.resolve(), RAW / rawname)
    rows.append({
        'pair_id': pair, 'gene': gene, 'indication_mesh_id': mesh, 'indication_mesh_term': term,
        'pair_set': 'benchmark' if is_b else 'post_cutoff', 'post_cutoff_group': group,
        'run': api, 'primary_run': primary, 'model': model, 'query_date': qdate,
        'verdict': o['verdict'], 'ICES': o['ICES'], 'HGC': o['HGC'], 'BIO_COH': o['BIO_COH'],
        'FUNC_ANIMAL': o['FUNC_ANIMAL'], 'CONSISTENCY': o['CONSISTENCY'],
        'genetically_supported': o['verdict'] in ('Strong', 'Very Strong'),
        'rationale': o['integration_summary'], 'notes': o['notes'],
        'n_claims': o['n_claims'], 'n_citations': o['c_refs'],
        'citations_removed': o['c_refs_removed'], 'citations_repaired': o['c_refs_repaired'],
        'citations_flagged': o['c_refs_flagged'],
        'condition_check': 'different_condition' if o['c_E1'] == 'True' else 'asked_condition',
        # Only a different-condition finding changes a verdict. (c_adj_verdict is the band of the adjusted ICES,
        # which differs from the model's own label for 6 assessments whose label does not match their ICES band.)
        'verdict_after_verification': o['c_adj_verdict'] if o['c_E1'] == 'True' else o['verdict'],
        'hgc_claim_backed': o['c_A_strict'] == 'True',
        'human_curation_supported': human,
        'evidence_category': cat,
        'borderline': border,
        'raw_file': rawname,
    })

# ------------------------------------------------------------------ claims / citations
RUNMAP = {}
for r in rows:
    RUNMAP[(r['pair_id'], 'stream' if (r['pair_set'] == 'benchmark' and r['run'] == 'streaming') or r['pair_set'] == 'post_cutoff' else 'batch')] = r['run']
claims = []
for c in claims_cl:
    t = claims_txt.get(c['claim_id'], {})
    claims.append({'claim_id': c['claim_id'], 'pair_id': c['pair'], 'run': RUNMAP[(c['pair'], c['run'])],
                   'section': c['section'], 'index': c['idx'], 'claim': t.get('summary', ''),
                   'citation_raw': t.get('citation', ''), 'n_citations': c['n_refs'],
                   'claim_support': c['support_clean'] or 'not_run',
                   'evidence_after_verification': c['evidence_after_clean'],
                   'backed_by_target_and_indication_record': c['strict_backed']})
cits = []
for f in refs:
    cits.append({'claim_id': f['claim_id'], 'pair_id': f['pair'], 'run': RUNMAP[(f['pair'], f['run'])],
                 'section': f['section'], 'source_field': f['source'], 'citation_raw': f['raw'], 'kind': f['kind'],
                 'lookup_status': f['status'], 'gene_relation': f['gene_relation'],
                 'verification': ACTION[f['action']], 'reason': f['reason'],
                 'identifier': f['clean_ident'], 'url': f['clean_url'],
                 'record_about_target_and_indication': f['gene_and_indication']})

OUT.mkdir(parents=True, exist_ok=True)
write(OUT / 'assessments.tsv', rows, list(rows[0]))
write(OUT / 'claims.tsv', claims, list(claims[0]))
write(OUT / 'citations.tsv', cits, list(cits[0]))

# ------------------------------------------------------------------ checks
C = collections.Counter
pairs = {(r['pair_set'], r['pair_id']) for r in rows}
print('pairs', C(s for s, _ in pairs), 'assessments', C((r['pair_set'], r['run']) for r in rows))
print('post groups', C(r['post_cutoff_group'] for r in rows if r['pair_set'] == 'post_cutoff'))
print('models', C(r['model'] for r in rows), 'missing dates', sum(not r['query_date'] for r in rows))
print('borderline', sum(r['borderline'] is True for r in rows if r['primary_run']))
print('evidence cats', C((r['pair_set'], r['evidence_category']) for r in rows if r['primary_run'] and r['evidence_category']))
sb = [r for r in rows if r['pair_set'] == 'benchmark' and r['primary_run']]
sup = [r for r in sb if r['genetically_supported']]
print('bench stream supported', len(sup), 'hgc backed', sum(r['hgc_claim_backed'] for r in sup))
cs = C(c['verification'] for c in cits if c['pair_id'] in bench and c['run'] == 'streaming')
n = sum(cs.values()); print('bench stream citations', n, {k: round(100 * v / n, 1) for k, v in cs.items()})
print('different condition (bench stream)', sum(r['condition_check'] == 'different_condition' for r in sb),
      'verdicts changed', sum(r['verdict'] != r['verdict_after_verification'] for r in sb))
print('claims', len(claims), C(c['claim_support'] for c in claims).most_common())
