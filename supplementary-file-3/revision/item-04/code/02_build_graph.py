"""Item #4: compile the existing results into an evidence-chain knowledge graph.

No new model runs and no network access. Inputs are files that already exist:
  * item-03 verification outputs (streaming run = the GPT-5 results shown on tigerai.bio)
      results/outputs.tsv, results/L5_v1.tsv, results/clean/{outputs,claims,refs}_clean.tsv,
      results/L2_refs.tsv, results/L3_refs.tsv, results/L3_full/claims.tsv, results/L4_claims.tsv,
      results/flips/pairs.tsv (batch rerun for stability)
  * the website's pp_13k.tsv (Minikel human genetic support + Citeline development outcome)

Output: one SQLite file the website reads (GCBHub-V2/evidence-graph/evidence_graph.sqlite).
The Obsidian vault is written by 02_obsidian_vault.py from this database.

Run with the item-03 venv:
  revision/item-03/.venv/bin/python revision/item-04/code/02_build_graph.py [--out PATH]   (after 01_independent.py)
"""
import argparse
import os
import re
import sqlite3
import time
from pathlib import Path

import pandas as pd

ROOT = Path(__file__).resolve().parents[3]          # result-query-openai/
I3_BY_SET = {'benchmark': ROOT / 'revision' / 'item-03' / 'results',
             'post_cutoff': ROOT / 'revision' / 'item-03' / 'results_postcutoff'}
I4_BY_SET = {'benchmark': Path(__file__).resolve().parents[1] / 'results',
             'post_cutoff': Path(__file__).resolve().parents[1] / 'results' / 'postcutoff'}
POSTCUT = ROOT / 'revision' / 'item-05' / 'results' / 'compiled' / 'post_cutoff_compiled.tsv'
RELEASE = ROOT / 'revision' / 'release' / 'out' / 'tigerai_assessments_20261204' / 'assessments.tsv'
INDIC = ROOT / 'genetic_support-main' / 'data' / 'indic.tsv'
SITE = Path('../GCBHub-V2')
DEFAULT_OUT = SITE / 'evidence-graph' / 'evidence_graph.sqlite'

RUN = 'stream'

# Citation kinds that point at a specific record (become record nodes).
# search / home / list / other_url / free_text / unmapped gene pages are not records.
RECORD_KINDS = {
    'pmid': ('PMID', 'paper'), 'pmcid': ('PMCID', 'paper'), 'doi': ('DOI', 'paper'),
    'omim': ('OMIM', 'mendelian'), 'pathway': ('Reactome', 'pathway'), 'go_term': ('GO', 'pathway'),
    'trait_page': ('Trait', 'trait'), 'book': ('NCBI Bookshelf', 'review'),
    'variant_page': ('Variant', 'variant'), 'clinvar_variant': ('ClinVar', 'variant'),
    'gene_page': (None, 'gene_page'),
}
SOURCE_LABEL = {
    'hpa': 'Human Protein Atlas', 'gwas': 'GWAS Catalog', 'gtex': 'GTEx', 'opentargets': 'Open Targets',
    'mgi': 'MGI', 'impc': 'IMPC', 'uniprot': 'UniProt', 'cosmic': 'COSMIC', 'intogen': 'IntOGen',
    'genebass': 'Genebass', 'clingen': 'ClinGen', 'monarch': 'Monarch', 'depmap': 'DepMap',
    'string': 'STRING', 'gnomad': 'gnomAD', 'ensembl': 'Ensembl', 'gencc': 'GenCC', 'ncbi_gene': 'NCBI Gene',
    'hgnc': 'HGNC', 'omim': 'OMIM', 'reactome': 'Reactome', 'go': 'Gene Ontology', 'pubmed': 'PubMed',
    'doi': 'DOI', 'clinvar': 'ClinVar', 'orphanet': 'Orphanet', 'decipher': 'DECIPHER', 'biogrid': 'BioGRID',
}


def read(path, **kw):
    return pd.read_csv(path, sep='\t', dtype=str, keep_default_na=False, **kw)


def fnum(x):
    try:
        return float(x)
    except (TypeError, ValueError):
        return None


def tf(x):
    return 1 if str(x).upper() == 'TRUE' else (0 if str(x).upper() == 'FALSE' else None)


def record_id(source, kind, ident):
    """Stable, human-readable node id for a cited record (None = not a record)."""
    if kind not in RECORD_KINDS or not ident:
        return None
    prefix, _ = RECORD_KINDS[kind]
    if kind == 'doi':
        return f'DOI:{ident.lower()}'
    if kind == 'gene_page':
        return f'{source}:{ident}'
    return f'{prefix}:{ident}'


def record_label(rid, kind, source, gene_hint):
    if kind == 'gene_page':
        return f'{SOURCE_LABEL.get(source, source)} · {gene_hint or rid.split(":", 1)[1]}'
    p, i = rid.split(':', 1)
    return f'{p} {i}'


def post_cutoff_meta():
    """pp_13k-like table for the post-cutoff pairs. Development outcomes come from the November 2026 Citeline
    extraction, which we cannot redistribute, so they are left empty; human-curated support is the rule of Minikel et
    al. applied to their data (item #5); therapy areas come from Minikel's indic.tsv, as for the benchmark."""
    pc = read(POSTCUT).set_index('uid')
    areas = read(INDIC).drop_duplicates('indication_mesh_id').set_index('indication_mesh_id').areas
    rel = read(RELEASE)
    grp = rel[rel.pair_set == 'post_cutoff'].set_index('pair_id').post_cutoff_group
    m = pd.DataFrame(index=pc.index)
    m['areas'] = pc.indication_mesh_id.map(areas).fillna('')
    m['target_status'] = pc.target_status
    m['similarity'] = pc.similarity
    m['post_cutoff_group'] = grp.reindex(pc.index).fillna('')
    for k in ['ccat', 'succ_p_1', 'succ_1_2', 'succ_2_3', 'succ_3_a', 'year_launch', 'assoc_source',
              'original_trait', 'assoc_mesh_id', 'assoc_mesh_term', 'original_link', 'assoc_year', 'l2g_share',
              'assoc_info']:
        m[k] = ''
    return m


def load_set(pair_set):
    """Pairs, claims and citation rows of one pair set (benchmark: streaming run; post-cutoff: its single run)."""
    I3 = I3_BY_SET[pair_set]
    I4 = I4_BY_SET[pair_set]
    t0 = time.time()

    # ---------------- pairs ----------------
    out = read(I3 / 'outputs.tsv')
    out = out[out.run == RUN].set_index('pair')
    l5 = read(I3 / 'L5_v1.tsv')
    l5 = l5[l5.run == RUN].set_index('pair')
    oc = read(I3 / 'clean' / 'outputs_clean.tsv')
    oc = oc[oc.run == RUN].set_index('pair')
    if pair_set == 'benchmark':
        fl = read(I3 / 'flips' / 'pairs.tsv').set_index('pair')
        pp = read(SITE / 'pp_13k.tsv').set_index('uid')
        pp['post_cutoff_group'] = ''
    else:
        fl = pd.DataFrame(columns=['ICES_batch', 'verdict_batch', 'flip_kind'])
        pp = post_cutoff_meta()

    pairs = []
    for uid, o in out.iterrows():
        a, c = l5.loc[uid], oc.loc[uid]
        f = fl.loc[uid] if uid in fl.index else None
        m = pp.loc[uid] if uid in pp.index else None
        mk = (lambda k: (m[k] if m is not None and m[k] not in ('', 'NA') else None))
        pairs.append(dict(
            uid=uid, target=o.target, mesh=o.mesh, indication=o.indication_asked,
            areas=mk('areas'),
            verdict=o.verdict, ICES=fnum(o.ICES), HGC=fnum(o.HGC), BIO_COH=fnum(o.BIO_COH),
            FUNC_ANIMAL=fnum(o.FUNC_ANIMAL), CONSISTENCY=fnum(o.CONSISTENCY),
            adj_ICES=fnum(a.adj_ICES), adj_verdict=a.adj_verdict, E1=tf(a.E1),
            F_source_contradiction=tf(a.F_source_contradiction),
            assessed_condition=a.assessed_condition, assessed_mapped=a.mapped_to, relation=a.relation,
            tier=c.tier, tier_strict=c.tier_strict, hgc_status=c.hgc_status,
            A_strict=tf(c.A_strict),
            n_refs=int(c.refs or 0), n_removed=int(c.refs_removed or 0),
            n_repaired=int(c.refs_repaired or 0), n_flagged=int(c.refs_flagged or 0),
            batch_ICES=fnum(f.ICES_batch) if f is not None else None,
            batch_verdict=f.verdict_batch if f is not None else None,
            flip_kind=(f.flip_kind or None) if f is not None else None,
            # Development outcome (Citeline via Minikel). Context only; never used to score.
            phase=mk('ccat'), succ_p_1=tf(mk('succ_p_1')), succ_1_2=tf(mk('succ_1_2')),
            succ_2_3=tf(mk('succ_2_3')), succ_3_a=tf(mk('succ_3_a')), year_launch=mk('year_launch'),
            # Human-curated genetic support (Minikel et al. 2024), best association for the pair.
            human_support=mk('target_status'), assoc_source=mk('assoc_source'),
            assoc_trait=mk('original_trait'), assoc_mesh=mk('assoc_mesh_id'),
            assoc_mesh_term=mk('assoc_mesh_term'), assoc_link=mk('original_link'),
            assoc_year=mk('assoc_year'), assoc_similarity=fnum(mk('similarity')),
            l2g_share=fnum(mk('l2g_share')), assoc_info=mk('assoc_info'),
            integration_summary=o.integration_summary, notes=o.notes,
            pair_set=pair_set, post_cutoff_group=mk('post_cutoff_group'),
        ))
    pairs = pd.DataFrame(pairs)

    # ---------------- independent evidence (01_independent.py) ----------------
    indep = read(I4 / 'independent_records.tsv')
    tcmp = read(I4 / 'type_comparison.tsv')
    human = {'gwas', 'mendelian', 'burden', 'qtl'}

    def human_status(g):
        g = g[g.type.isin(human)]
        st = set(g.status)
        missed = bool(st & {'model_denied', 'not_mentioned'})
        if 'recalled' in st:
            return 'partial' if missed else 'recalled'
        if missed:
            return 'missed'
        if 'model_only' in st:
            return 'model_only'
        return 'none'
    hs = tcmp.groupby('uid')[['type', 'status']].apply(human_status)
    n_at = indep[indep.at_indication == '1'].groupby('uid').size()
    pairs['indep_human'] = pairs.uid.map(hs).fillna('none')
    pairs['indep_n_at'] = pairs.uid.map(n_at).fillna(0).astype(int)
    for col in ['sim', 'pval', 'beta', 'odds_ratio', 'l2g_share', 'pic_h4', 'pic_qtl_pval', 'ot_score']:
        indep[col] = indep[col].map(fnum)
    for col in ['strong', 'at_indication']:
        indep[col] = indep[col].astype(int)
    for col in ['db_n_at_indication', 'model_for', 'model_against']:
        tcmp[col] = tcmp[col].astype(int)
    tcmp['db_best_sim'] = tcmp.db_best_sim.map(fnum)
    indep = indep.replace({'': None})
    tcmp = tcmp.replace({'': None})
    print(f'[{pair_set}] independent records {len(indep):,}; pair status {pairs.indep_human.value_counts().to_dict()}')
    print(f'[{pair_set}] pairs {len(pairs)}  ({time.time()-t0:.0f}s)')

    # ---------------- claims ----------------
    cl = read(I3 / 'claims.tsv')
    cl = cl[cl.run == RUN]
    cc = read(I3 / 'clean' / 'claims_clean.tsv').set_index('claim_id')
    l3 = read(I3 / 'L3_full' / 'claims.tsv')
    # The LLM sometimes echoed ids as "PAIR|stream|[HGC|2]"; normalise so these labels are not lost.
    l3['claim_id'] = l3.claim_id.str.replace('[', '', regex=False).str.replace(']', '', regex=False)
    l3 = l3.drop_duplicates('claim_id').set_index('claim_id')
    l4 = read(I3 / 'L4_claims.tsv')
    l4 = l4[l4.run == RUN].set_index('claim_id')
    claims = cl[['claim_id', 'pair', 'section', 'idx', 'summary']].rename(columns={'pair': 'uid', 'summary': 'text'})
    claims = claims.join(cc[['evidence_after_clean', 'strict_backed']], on='claim_id')
    claims = claims.join(l3[['polarity', 'support', 'about_asked_condition', 'explanation']].add_prefix('l3_'), on='claim_id')
    claims = claims.join(l4[['relevance', 'best_sim']].add_prefix('l4_'), on='claim_id')
    # GPT-5 audit (item-03 18_audit.py): when a claim's only sources are generic gene pages with nothing
    # disease-specific retrieved, the claim-checking agent's 'supported' / 'partially supported' labels were not
    # reproducible, so 14_clean.py shows them as cannot_assess. The original label is kept in l3_support_llm.
    claims = claims.join(cc[['support_clean']], on='claim_id')
    claims['l3_support_llm'] = claims.l3_support
    demoted = claims.support_clean.eq('cannot_assess') & claims.l3_support.isin(['supported', 'partially_supported'])
    claims.loc[demoted, 'l3_support'] = 'cannot_assess'
    claims.loc[demoted, 'l3_explanation'] = (
        'Not assessable: the only source cited is a generic gene page, and nothing specific to this claim could be '
        'retrieved from it. (The claim-checking agent first labeled it "' +
        claims.loc[demoted, 'l3_support_llm'].str.replace('_', ' ') +
        '"; an independent audit could not reproduce such labels, so they are not counted.)')
    claims = claims.drop(columns=['support_clean'])
    print(f'[{pair_set}] claims relabelled cannot_assess after the audit: {int(demoted.sum()):,}')
    claims['idx'] = claims.idx.astype(int)
    claims['strict_backed'] = claims.strict_backed.map(tf)
    claims['l4_best_sim'] = claims.l4_best_sim.map(fnum)
    claims = claims.fillna('').replace({'': None})
    print(f'[{pair_set}] claims {len(claims)}')

    # ---------------- citations ----------------
    rc = read(I3 / 'clean' / 'refs_clean.tsv')
    l2 = read(I3 / 'L2_refs.tsv')
    assert len(rc) == len(l2) and (rc.claim_id.values == l2.claim_id.values).all(), 'refs/L2 misaligned'
    rc['resolved_title'] = l2.resolved_title.values
    rc['pheno_mesh'] = l2.pheno_mesh.values
    rc['detail'] = l2.detail.values
    rc = rc[rc.run == RUN].copy()
    l3r = read(I3 / 'L3_refs.tsv')
    l3r = l3r[l3r.run == RUN].drop_duplicates(['claim_id', 'ident']).set_index(['claim_id', 'ident'])
    rc = rc.join(l3r[['ot_sources', 'n_db_records', 'best_disease', 'L3_label']], on=['claim_id', 'ident'])
    return pairs, claims, rc, indep, tcmp


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--out', default=str(DEFAULT_OUT))
    args = ap.parse_args()
    t0 = time.time()

    parts = [load_set(s) for s in ('benchmark', 'post_cutoff')]
    pairs = pd.concat([p[0] for p in parts], ignore_index=True)
    claims = pd.concat([p[1] for p in parts], ignore_index=True)
    rc = pd.concat([p[2] for p in parts], ignore_index=True)
    indep = pd.concat([p[3] for p in parts], ignore_index=True)
    tcmp = pd.concat([p[4] for p in parts], ignore_index=True)
    assert pairs.uid.is_unique and claims.claim_id.is_unique, 'pair or claim ids collide across pair sets'
    for col in ['E1', 'F_source_contradiction', 'A_strict', 'succ_p_1', 'succ_1_2', 'succ_2_3', 'succ_3_a']:
        pairs[col] = pairs[col].astype('Int64')     # keep 0/1 integers after the concat with empty outcomes
    print(f'pairs {len(pairs)} ({pairs.pair_set.value_counts().to_dict()}); claims {len(claims)}')
    target_of = dict(zip(pairs.uid, pairs.target))
    rc['record_id'] = [
        record_id(s, k, ci) if a != 'remove' else None
        for s, k, ci, a in zip(rc.source, rc.kind, rc.clean_ident, rc.action)
    ]
    # One node per paper: a DOI and a PMID with the same resolved title are the same record (PMID wins).
    is_paper = rc.kind.isin(['pmid', 'pmcid', 'doi']) & rc.record_id.notna() & (rc.resolved_title.str.len() > 25)
    norm = rc.resolved_title.str.lower().str.replace(r'[^a-z0-9]', '', regex=True)
    cand = pd.DataFrame({'rid': rc.record_id[is_paper], 'norm': norm[is_paper]}).drop_duplicates()
    cand['rank'] = cand.rid.str.startswith('PMID:').map({True: 0, False: 1})
    canon = cand.sort_values(['norm', 'rank', 'rid']).groupby('norm').rid.first()
    alias = {r: canon[n] for r, n in zip(cand.rid, cand.norm) if canon[n] != r}
    rc['record_id'] = rc.record_id.map(lambda x: alias.get(x, x))
    print(f'paper records merged by title: {len(alias)}')
    rc['url'] = rc.clean_url.where(rc.clean_url != '', rc.raw)
    rc['url'] = [u if re.match(r'https?://', u or '') else
                 (f'https://pubmed.ncbi.nlm.nih.gov/{u.split(":")[-1]}/' if k == 'pmid' else
                  f'https://doi.org/{u.split("doi:")[-1]}' if k == 'doi' else None)
                 for u, k in zip(rc.url, rc.kind)]
    rc['ord'] = rc.groupby('claim_id').cumcount()
    cits = rc[['claim_id', 'ord', 'pair', 'section', 'raw', 'source', 'kind', 'ident', 'clean_ident',
               'action', 'reason', 'url', 'record_id', 'status', 'gene_relation', 'topic',
               'gene_and_indication', 'resolved_title', 'ot_sources', 'n_db_records', 'best_disease',
               'L3_label']].rename(columns={'pair': 'uid'})
    cits['gene_and_indication'] = cits.gene_and_indication.map(tf)
    cits = cits.fillna('').replace({'': None})
    print(f'citations {len(cits)}')

    # ---------------- records ----------------
    r = cits[cits.record_id.notna()].copy()
    r['target'] = r.uid.map(target_of)
    r['mesh'] = r.uid.str.split('-', n=1).str[1]
    titles = (rc[rc.resolved_title != ''].assign(rid=rc.record_id)
              .dropna(subset=['rid']).groupby('rid').resolved_title.first())
    pheno = (rc[rc.pheno_mesh != ''].assign(rid=rc.record_id)
             .dropna(subset=['rid']).groupby('rid').pheno_mesh.first())
    g = r.groupby('record_id')
    recs = pd.DataFrame({
        'kind': g.kind.first(), 'source': g.source.first(), 'url': g.url.first(),
        'n_pairs': g.uid.nunique(), 'n_genes': g.target.nunique(), 'n_indications': g.mesh.nunique(),
        'n_citations': g.size(),
        'n_kept': g.action.apply(lambda s: int((s == 'keep').sum())),
        'n_repaired': g.action.apply(lambda s: int((s == 'repair').sum())),
        'n_flagged': g.action.apply(lambda s: int((s == 'flag').sum())),
        'gene_hint': g.target.first(),
    })
    recs['title'] = titles.reindex(recs.index)
    recs['pheno_mesh'] = pheno.reindex(recs.index)
    recs['category'] = recs.kind.map(lambda k: RECORD_KINDS[k][1])
    recs['label'] = [record_label(i, k, s, gh) for i, k, s, gh in zip(recs.index, recs.kind, recs.source, recs.gene_hint)]
    recs = recs.drop(columns='gene_hint').reset_index().rename(columns={'index': 'record_id'})
    recs = recs.fillna('').replace({'': None})
    print(f'records {len(recs)}  (shared by >=2 pairs: {(recs.n_pairs >= 2).sum()})')

    # ---------------- genes / indications ----------------
    sup = pairs.ICES >= 4
    genes = pairs.assign(sup=sup).groupby('target').agg(
        n_pairs=('uid', 'size'), n_supported=('sup', 'sum'), max_ICES=('ICES', 'max')).reset_index()
    genes = genes.rename(columns={'target': 'symbol'})
    inds = pairs.assign(sup=sup).groupby('mesh').agg(
        name=('indication', 'first'), areas=('areas', 'first'), n_pairs=('uid', 'size'),
        n_supported=('sup', 'sum'), max_ICES=('ICES', 'max')).reset_index()

    # ---------------- write ----------------
    outp = Path(args.out)
    outp.parent.mkdir(parents=True, exist_ok=True)
    tmp = outp.with_suffix('.tmp')
    if tmp.exists():
        tmp.unlink()
    con = sqlite3.connect(tmp)
    pairs.to_sql('pairs', con, index=False)
    claims.to_sql('claims', con, index=False)
    cits.to_sql('citations', con, index=False)
    recs.to_sql('records', con, index=False)
    genes.to_sql('genes', con, index=False)
    indep.to_sql('independent', con, index=False)
    tcmp.to_sql('type_cmp', con, index=False)
    inds.to_sql('indications', con, index=False)
    pd.DataFrame(sorted(alias.items()), columns=['alias', 'record_id']).to_sql('record_alias', con, index=False)
    meta = pd.DataFrame([
        ('built_at', time.strftime('%Y-%m-%d %H:%M:%S')),
        ('run', 'GPT-5 (gpt-5-2025-08-07, reasoning high), manuscript prompt; benchmark: streaming run; '
                'post-cutoff: single run'),
        ('source', 'item-03 verification layers L0-L5 + cleaned output (benchmark and post-cutoff); pp_13k.tsv '
                   '(Minikel 2024, Citeline) for benchmark outcomes; post-cutoff outcomes not included (Citeline '
                   'licence); independent evidence: Minikel assoc.tsv + Open Targets Platform (01_independent.py)'),
        ('n_pairs', str(len(pairs))),
        ('n_pairs_benchmark', str(int((pairs.pair_set == 'benchmark').sum()))),
        ('n_pairs_post_cutoff', str(int((pairs.pair_set == 'post_cutoff').sum()))), ('n_claims', str(len(claims))),
        ('n_citations', str(len(cits))), ('n_records', str(len(recs))),
    ], columns=['key', 'value'])
    meta.to_sql('meta', con, index=False)
    con.executescript('''
        CREATE UNIQUE INDEX ix_pairs_uid ON pairs(uid);
        CREATE INDEX ix_pairs_target ON pairs(target);
        CREATE INDEX ix_pairs_mesh ON pairs(mesh);
        CREATE INDEX ix_pairs_ices ON pairs(ICES);
        CREATE INDEX ix_pairs_set ON pairs(pair_set);
        CREATE UNIQUE INDEX ix_claims_id ON claims(claim_id);
        CREATE INDEX ix_claims_uid ON claims(uid);
        CREATE INDEX ix_cits_claim ON citations(claim_id);
        CREATE INDEX ix_cits_uid ON citations(uid);
        CREATE INDEX ix_cits_record ON citations(record_id);
        CREATE UNIQUE INDEX ix_records_id ON records(record_id);
        CREATE UNIQUE INDEX ix_alias ON record_alias(alias);
        CREATE INDEX ix_records_npairs ON records(n_pairs);
        CREATE UNIQUE INDEX ix_genes ON genes(symbol);
        CREATE UNIQUE INDEX ix_inds ON indications(mesh);
        CREATE INDEX ix_indep_uid ON independent(uid);
        CREATE INDEX ix_tcmp_uid ON type_cmp(uid);
    ''')
    con.commit()
    con.execute('VACUUM')
    con.close()
    os.replace(tmp, outp)
    print(f'wrote {outp}  {outp.stat().st_size/1e6:.1f} MB  ({time.time()-t0:.0f}s)')


if __name__ == '__main__':
    main()
