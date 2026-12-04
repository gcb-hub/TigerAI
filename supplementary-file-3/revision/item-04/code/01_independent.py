"""Item #4, step 1: independent evidence layer (free, offline, no model calls).

The evidence chain in 01_build_graph.py starts from what GPT-5 wrote. This step adds evidence that does NOT come
from the model, so each verdict can be compared with the databases:

  * Minikel et al. 2024 association table (genetic_support-main/data/assoc.tsv.gz): GWAS (Open Targets Genetics,
    with p-value, effect size, L2G share), OMIM, PICCOLO QTL colocalisation (H4), Genebass burden, intOGen.
  * Open Targets Platform gene-disease records for the target, genetic/somatic/animal sources only (read from the
    item-03 HTTP cache; nothing is fetched). Drug and clinical sources are never used.

Each record is linked to the asked indication by Minikel's MeSH similarity (>= 0.8 counts as the indication).
A record counts as evidence only if it passes Minikel's default strength filters (OTG L2G share >= 0.5, PICCOLO
H4 >= 0.9) or, for Open Targets, a datasource score >= 0.5 for GWAS credible sets and ClinVar (other curated
sources: any record). Weaker records are kept for display (strong = 0) but never count. Records and model claims are grouped into evidence types; per pair and type:

  recalled        databases have evidence at the indication and the model claims evidence of that type
  model_denied    databases have evidence, but the model says there is none
  not_mentioned   databases have evidence, the model does not address that type
  model_only      the model claims evidence of that type, these databases have none at the indication
  agree_none      neither (the model explicitly says none, or says nothing)

Outputs (revision/item-04/results/): independent_records.tsv, type_comparison.tsv, INDEPENDENT.md

Run: revision/item-03/.venv/bin/python revision/item-04/code/01_independent.py
"""
import csv
import gzip
import importlib.util
import json
import re
import sys
from collections import Counter, defaultdict
from pathlib import Path

import pandas as pd

HERE = Path(__file__).resolve().parent
I3CODE = HERE.parents[1] / 'item-03' / 'code'
sys.path.insert(0, str(I3CODE))
from common import COHORT, MINIKEL, RESULTS, GeneIndex, Http, load_mesh, load_similarity  # noqa: E402

spec = importlib.util.spec_from_file_location('l3s', I3CODE / '05_l3_structured.py')
l3s = importlib.util.module_from_spec(spec)
spec.loader.exec_module(l3s)

# ITEM03_COHORT=postcutoff reads the item-03 post-cutoff outputs and writes to results/postcutoff/.
OUT = HERE.parent / 'results' / ('postcutoff' if COHORT == 'postcutoff' else '')
OUT.mkdir(exist_ok=True)
SIM_CUTOFF = 0.8
MIN_L2G = 0.5           # Minikel default min_share
MIN_H4 = 0.9            # Minikel default min_h4
OT_MIN_SCORE = {'gwas_credible_sets': 0.5, 'eva': 0.5}


def minikel_strong(r):
    if r['source'] == 'OTG':
        v = fnum(r['l2g_share'])
        return v is not None and v >= MIN_L2G
    if r['source'] == 'PICCOLO':
        v = fnum(r['pic_h4'])
        return v is not None and v >= MIN_H4
    return True
KEEP_SIM = 0.5          # related-disease records kept for display
MAX_PER_TYPE = 25
RUN = 'stream'

TYPES = ['gwas', 'mendelian', 'burden', 'qtl', 'somatic', 'animal']
TYPE_LABEL = {'gwas': 'GWAS / fine-mapping', 'mendelian': 'Mendelian disease', 'burden': 'Rare-variant burden',
              'qtl': 'QTL colocalisation / MR', 'somatic': 'Somatic (cancer drivers)', 'animal': 'Mouse models'}
HUMAN = {'gwas', 'mendelian', 'burden', 'qtl'}

MINIKEL_TYPE = {'OTG': 'gwas', 'OMIM': 'mendelian', 'PICCOLO': 'qtl', 'Genebass': 'burden', 'intOGen': 'somatic'}
OT_TYPE = {
    'gwas_credible_sets': 'gwas', 'gene_burden': 'burden',
    'clingen': 'mendelian', 'gene2phenotype': 'mendelian', 'genomics_england': 'mendelian', 'orphanet': 'mendelian',
    'eva': 'mendelian', 'uniprot_literature': 'mendelian', 'uniprot_variants': 'mendelian',
    'intogen': 'somatic', 'cancer_gene_census': 'somatic', 'eva_somatic': 'somatic',
    'impc': 'animal',
}
OT_LABEL = {'gwas_credible_sets': 'OT GWAS credible sets', 'gene_burden': 'OT gene burden', 'clingen': 'ClinGen',
            'gene2phenotype': 'Gene2Phenotype', 'genomics_england': 'PanelApp', 'orphanet': 'Orphanet',
            'eva': 'ClinVar (EVA)', 'uniprot_literature': 'UniProt literature', 'uniprot_variants': 'UniProt variants',
            'intogen': 'IntOGen', 'cancer_gene_census': 'Cancer Gene Census', 'eva_somatic': 'ClinVar somatic',
            'impc': 'IMPC'}

# Model side: which evidence type a claim is about (citation sources first, then wording).
SRC_TYPE = {
    'gwas': 'gwas', 'opentargets': 'gwas', 'finngen': 'gwas', 'pan.ukbb': 'gwas',
    'omim': 'mendelian', 'clingen': 'mendelian', 'gencc': 'mendelian', 'orphanet': 'mendelian',
    'panelapp': 'mendelian', 'clinvar': 'mendelian', 'gene2phenotype': 'mendelian', 'decipher': 'mendelian',
    'monarch': 'mendelian', 'genebass': 'burden', 'azphewas': 'burden',
    'cosmic': 'somatic', 'intogen': 'somatic', 'intogen.org': 'somatic', 'cbioportal': 'somatic',
    'mgi': 'animal', 'impc': 'animal', 'mousephenotype.org': 'animal', 'informatics.jax.org': 'animal',
}
KW = [
    ('qtl', re.compile(r'\b(e|p|s)QTL|\bQTLs?\b|coloc|Mendelian randomi[sz]ation|\bMR\b|\bTWAS\b|\bPWAS\b', re.I)),
    ('burden', re.compile(r'burden|exome[- ]wide|Genebass|rare[- ]variant (association|aggregat)|collapsing|'
                          r'(pLoF|loss-of-function) carriers', re.I)),
    ('gwas', re.compile(r'\bGWAS|genome-wide|fine-?mapp|credible[- ]set|lead (variant|SNP)|\bloc(us|i)\b|'
                        r'\bL2G\b|locus-to-gene|association stud', re.I)),
    ('mendelian', re.compile(r'Mendelian|\bOMIM\b|biallelic|bi-allelic|monoallelic|de novo|autosomal|X-linked|'
                             r'pathogenic variant|ClinGen|GenCC|Orphanet|PanelApp|ClinVar|Gene2Phenotype|DECIPHER|'
                             r'caus(e|es|ing) .{0,40}(syndrome|disorder|disease)|syndrome', re.I)),
    ('somatic', re.compile(r'somatic|driver gene|cancer driver|COSMIC|IntOGen|Cancer Gene Census|TCGA|'
                           r'recurrent(ly)? mutat|hotspot', re.I)),
    ('animal', re.compile(r'knock-?out|knock-?in|\bmice\b|\bmouse\b|\bMGI\b|\bIMPC\b|zebrafish|\brat\b|'
                          r'Drosophila|transgenic', re.I)),
]


def read(p):
    return pd.read_csv(p, sep='\t', dtype=str, keep_default_na=False)


def fnum(x):
    try:
        return float(x)
    except (TypeError, ValueError):
        return None


def main():
    out = read(RESULTS / 'outputs.tsv')
    out = out[out.run == RUN]
    pairs = list(zip(out.pair, out.target, out.mesh))
    asked = {m for _, _, m in pairs}
    sim = load_similarity(asked)
    names, trees = load_mesh()

    def narrower(a, m):
        return any(tm.startswith(ta + '.') for ta in trees.get(a, []) for tm in trees.get(m, []))

    def msim(a, m):
        # Minikel's rule: similarity >= 0.8 (no MeSH-descendant shortcut, which over-matches broad terms
        # such as Neoplasms)
        if a == m:
            return 1.0
        return sim.get((a, m))

    # ---------------- Minikel associations ----------------
    targets = {t for _, t, _ in pairs}
    mk = defaultdict(list)
    with gzip.open(MINIKEL / 'assoc.tsv.gz', 'rt') as f:
        for r in csv.DictReader(f, delimiter='\t'):
            if r['gene'] in targets and r['source'] in MINIKEL_TYPE:
                mk[r['gene']].append(r)
    print(f'Minikel associations for our targets: {sum(map(len, mk.values())):,}', file=sys.stderr)

    # ---------------- Open Targets (cache only) ----------------
    genes = GeneIndex()
    http = Http()
    terms = l3s.load_ontologies()
    # same MeSH mapping as 05_l3_structured.term_mesh (copied: it is nested there)
    mesh_by_name = defaultdict(set)
    with gzip.open(MINIKEL / 'mesh_all_vocab.tsv.gz', 'rt') as f:
        next(f)
        for line in f:
            k, v = line.rstrip('\n').split('\t', 1)
            mesh_by_name[v.lower()].add(k)
    scr2best = {}
    with gzip.open(MINIKEL / 'mesh_scr_to_best.tsv.gz', 'rt') as f:
        next(f)
        for line in f:
            p = line.rstrip('\n').split('\t')
            if len(p) >= 2:
                scr2best[p[0]] = p[1]
    memo = {}

    def term_mesh(tid):
        if tid in memo:
            return memo[tid]
        t = terms.get(tid)
        res = (set(), 'unmapped')
        if t:
            if t['mesh']:
                res = ({scr2best.get(m, m) for m in t['mesh']}, 'xref')
            else:
                hit = set()
                for nm in [t['name']] + t['syn']:
                    hit |= mesh_by_name.get(nm.lower(), set())
                if hit:
                    res = ({scr2best.get(m, m) for m in hit}, 'name')
                else:
                    level, seen = set(t['parents']), set()
                    for d in (1, 2, 3):
                        level -= seen
                        seen |= level
                        got = {scr2best.get(m, m) for p in level for m in (terms.get(p) or {}).get('mesh', [])}
                        if got:
                            res = (got, f'ancestor{d}')
                            break
                        level = {pp for p in level for pp in (terms.get(p) or {}).get('parents', [])}
        memo[tid] = res
        return res

    ot, missing = {}, 0
    for t in sorted(targets):
        ensg = genes.rec.get(t, {}).get('ensembl_gene_id', '')
        rows, i, ok = [], 0, bool(ensg)
        while ok:
            hit = http.get_cached('opentargets', f'{ensg}#p{i}')
            if hit is None or hit[0] != 200:
                ok = False if i == 0 else ok
                break
            d = json.loads(hit[1]).get('data', {}).get('target')
            if not d:
                break
            ad = d['associatedDiseases']
            rows += ad['rows']
            if len(rows) >= ad['count'] or not ad['rows']:
                break
            i += 1
        if not ok:
            missing += 1
            ot[t] = None
        else:
            ot[t] = rows
    print(f'Open Targets targets from cache: {len(targets) - missing}/{len(targets)} (missing {missing})', file=sys.stderr)

    # ---------------- independent records per pair ----------------
    rec_rows = []
    for uid, t, a in pairs:
        per_type = defaultdict(list)
        for r in mk.get(t, []):
            s = msim(a, r['mesh_id'])
            if s is None or s < KEEP_SIM:
                continue
            per_type[MINIKEL_TYPE[r['source']]].append({
                'uid': uid, 'type': MINIKEL_TYPE[r['source']], 'db': f"Minikel:{r['source']}",
                'db_label': {'OTG': 'Open Targets Genetics GWAS', 'OMIM': 'OMIM', 'PICCOLO': 'PICCOLO QTL coloc',
                             'Genebass': 'Genebass burden', 'intOGen': 'intOGen'}[r['source']],
                'trait': r['original_trait'] or r['mesh_term'], 'mesh': r['mesh_id'], 'mesh_term': r['mesh_term'],
                'sim': round(s, 3), 'strong': int(minikel_strong(r)),
                'at_indication': int(s >= SIM_CUTOFF and minikel_strong(r)),
                'pval': fnum(r['pval']), 'beta': fnum(r['beta']), 'odds_ratio': fnum(r['odds_ratio']),
                'l2g_share': fnum(r['l2g_share']), 'pic_h4': fnum(r['pic_h4']), 'pic_qtl_pval': fnum(r['pic_qtl_pval']),
                'year': r['year'] or None, 'link': r['original_link'] or None, 'info': r['extra_info'] or None,
                'ot_score': None,
            })
        for row in ot.get(t) or []:
            ms, how = term_mesh(row['disease']['id'])
            best = None
            for m in ms:
                v = msim(a, m)
                if v is not None and (best is None or v > best[0]):
                    best = (v, m)
            if best is None or best[0] < KEEP_SIM:
                continue
            for ds in row['datasourceScores']:
                ty = OT_TYPE.get(ds['id'])
                if not ty or ds['score'] <= 0:
                    continue
                did = row['disease']['id']
                strong = ds['score'] >= OT_MIN_SCORE.get(ds['id'], 0)
                per_type[ty].append({
                    'uid': uid, 'type': ty, 'db': f"OT:{ds['id']}", 'db_label': OT_LABEL[ds['id']],
                    'trait': row['disease']['name'], 'mesh': best[1], 'mesh_term': names.get(best[1], best[1]),
                    'sim': round(best[0], 3), 'strong': int(strong),
                    'at_indication': int(best[0] >= SIM_CUTOFF and strong),
                    'pval': None, 'beta': None, 'odds_ratio': None, 'l2g_share': None, 'pic_h4': None,
                    'pic_qtl_pval': None, 'year': None,
                    'link': f"https://platform.opentargets.org/evidence/{genes.rec[t]['ensembl_gene_id']}/{did}",
                    'info': f'mapped via {how}', 'ot_score': round(ds['score'], 4),
                })
        for ty, rs in per_type.items():
            rs.sort(key=lambda r: (-r['at_indication'], -r['strong'], -r['sim'], r['pval'] if r['pval'] is not None else 1.0,
                                   -(r['ot_score'] or 0)))
            rec_rows += rs[:MAX_PER_TYPE]
    recs = pd.DataFrame(rec_rows)
    recs.to_csv(OUT / 'independent_records.tsv', sep='\t', index=False)
    print(f'independent records kept: {len(recs):,} ({recs.at_indication.astype(int).sum():,} at the indication)',
          file=sys.stderr)

    # ---------------- model side ----------------
    cl = read(RESULTS / 'claims.tsv')
    cl = cl[cl.run == RUN]
    l3 = read(RESULTS / 'L3_full' / 'claims.tsv').set_index('claim_id')
    l2 = read(RESULTS / 'L2_refs.tsv')
    l2 = l2[l2.run == RUN]
    srcs = l2.groupby('claim_id').source.apply(set).to_dict()
    NEG = l3s.NEG
    model = defaultdict(lambda: defaultdict(lambda: {'for': [], 'against': []}))
    for c in cl.itertuples():
        if c.section not in ('HGC', 'FUNC_ANIMAL'):
            continue
        types = {SRC_TYPE[s] for s in srcs.get(c.claim_id, ()) if s in SRC_TYPE}
        types |= {ty for ty, rx in KW if rx.search(c.summary)}
        if c.section == 'FUNC_ANIMAL':
            types &= {'animal'}
        else:
            types -= {'animal'}
        if not types:
            continue
        if c.claim_id in l3.index:
            lab = l3.loc[c.claim_id]
            if lab.about_asked_condition == 'no':
                continue
            pol = {'asserts_evidence_for': 'for', 'asserts_absence_or_against': 'against'}.get(lab.polarity)
            if pol is None:          # descriptive context: counts as 'for' only if it is clearly positive
                pol = 'for' if not NEG.search(c.summary) else None
        else:
            pol = 'against' if NEG.search(c.summary) else 'for'
        if pol is None:
            continue
        for ty in types:
            model[c.pair][ty][pol].append(c.claim_id)

    # ---------------- comparison ----------------
    at = recs[recs.at_indication.astype(int) == 1] if len(recs) else recs
    db_at = at.groupby(['uid', 'type']).size().to_dict()
    db_best = recs.groupby(['uid', 'type']).sim.max().to_dict()
    cmp_rows = []
    for uid, t, a in pairs:
        for ty in TYPES:
            n_db = db_at.get((uid, ty), 0)
            m = model[uid][ty]
            mfor, magainst = len(m['for']), len(m['against'])
            if n_db:
                status = 'recalled' if mfor else ('model_denied' if magainst else 'not_mentioned')
            else:
                status = 'model_only' if mfor else 'agree_none'
            cmp_rows.append({'uid': uid, 'type': ty, 'db_n_at_indication': n_db,
                             'db_best_sim': db_best.get((uid, ty)), 'model_for': mfor, 'model_against': magainst,
                             'status': status, 'model_claims': ';'.join(m['for'] + m['against'])})
    cmp = pd.DataFrame(cmp_rows)
    cmp.to_csv(OUT / 'type_comparison.tsv', sep='\t', index=False)

    # ---------------- summary ----------------
    ices = dict(zip(out.pair, out.ICES.astype(float)))
    cmp['supported'] = cmp.uid.map(ices) >= 4
    L = ['# Independent evidence vs the model (item #4)', '',
         'Free and offline. Databases: Minikel et al. 2024 associations (OTG GWAS, OMIM, PICCOLO, Genebass, intOGen) and',
         'Open Targets Platform genetic/somatic/animal sources (cached 2026-11-19; drug and clinical sources excluded).',
         f'"At the indication" = MeSH similarity >= {SIM_CUTOFF} and a strong record (OTG L2G >= 0.5, PICCOLO H4 >= 0.9, '
         'OT credible sets / ClinVar score >= 0.5). Model side = HGC claims '
         '(FUNC_ANIMAL for mouse) typed by citation source and wording, with the item-03 L3 polarity.', '',
         f'Open Targets missing from cache for {missing} of {len(targets)} targets.', '']
    n_sup = sum(v >= 4 for v in ices.values())
    for title, d in [(f'All {len(pairs):,} pairs', cmp), (f'Pairs with ICES >= 4 ({n_sup:,})', cmp[cmp.supported])]:
        L += [f'## {title}', '', '| evidence type | DB has it at indication | model recalled | model denied | '
              'not mentioned | model only (no DB record) | recall |', '|---|--:|--:|--:|--:|--:|--:|']
        for ty in TYPES:
            x = d[d.type == ty].status.value_counts()
            dbn = x.get('recalled', 0) + x.get('model_denied', 0) + x.get('not_mentioned', 0)
            rec = f"{100 * x.get('recalled', 0) / dbn:.1f}%" if dbn else '—'
            L.append(f"| {TYPE_LABEL[ty]} | {dbn:,} | {x.get('recalled', 0):,} | {x.get('model_denied', 0):,} | "
                     f"{x.get('not_mentioned', 0):,} | {x.get('model_only', 0):,} | {rec} |")
        # pair level, human genetics
        h = d[d.type.isin(HUMAN)].groupby('uid').agg(
            db=('db_n_at_indication', lambda s: (s > 0).any()),
            rec=('status', lambda s: (s == 'recalled').any()),
            mfor=('model_for', lambda s: (s > 0).any()))
        dbp, mp = int(h.db.sum()), int(h.mfor.sum())
        L += ['', f'Pair level, human genetics (GWAS, Mendelian, burden, QTL): databases have evidence at the indication '
              f'for **{dbp:,}** pairs; the model recalled at least one of those types for **{int(h.rec.sum()):,}** '
              f'({100 * h.rec.sum() / max(dbp, 1):.1f}%). The model claims human genetic evidence for **{mp:,}** pairs; '
              f'**{int((h.mfor & h.db).sum()):,}** ({100 * (h.mfor & h.db).sum() / max(mp, 1):.1f}%) have independent '
              'database evidence at the indication.', '']
    L += ['## Caveats', '',
          '- Open Targets is the current release (fetched 2026-11); some records post-date the model\'s training cutoff '
          '(Sept 2024). Minikel\'s table is a 2023 snapshot.',
          '- "Model only" is not the same as wrong: these databases miss sources the model may know (literature, other '
          'consortia). "Not mentioned" is not the same as unknown: the model may have judged the record irrelevant.',
          '- Claim typing uses citation sources and keywords; a claim can count for more than one type.', '']
    (OUT / 'INDEPENDENT.md').write_text('\n'.join(L))
    print('\n'.join(L))


if __name__ == '__main__':
    main()
