# TigerAI GPT-5 assessments (release 2026-12-04)

GPT-5 assessments of the causal human genetic evidence for 19,841 target–indication (T-I) pairs, scored with the
TigerAI ICES protocol, with the results of the agentic verification workflow.

- 13,022 benchmark pairs (Minikel et al., 2024). Each pair was scored twice with the same model: once through the
  streaming Responses API (the run used in the main analyses) and once through the Batch API.
- 6,819 post-cutoff pairs from an updated Citeline extraction (November 2026) that are not in the benchmark. Each was
  scored once. Of these, 1,711 form the post-cutoff validation set (outcome recorded after the GPT-5 knowledge cutoff of
  30 September 2024), 4,517 are programs still in clinical development (open predictions), and 591 are neither.

Model: `gpt-5-2025-08-07`, reasoning effort high, no tools, structured output. Prompt: the manuscript prompt.

Development outcomes are not included: they come from Citeline (Informa), which we cannot redistribute. Phase
outcomes for the benchmark pairs are available from https://github.com/ericminikel/genetic_support/.

License: CC BY 4.0. Please cite the TigerAI paper.

## Files

| File | Rows | One row per |
|---|---|---|
| `assessments.tsv` | 32,863 | assessment (pair × run): 26,044 benchmark + 6,819 post-cutoff |
| `claims.tsv` | 361,283 | claim in an assessment (an evidence item under HGC, BIO_COH, FUNC_ANIMAL or CONSISTENCY) |
| `citations.tsv` | 404,927 | citation behind a claim, with its verification result |

Tab-separated, UTF-8. Join `claims` and `citations` to `assessments` on (`pair_id`, `run`), and `citations` to
`claims` on `claim_id`. The raw API responses (including the model's reasoning summaries) are in the companion archive
`tigerai_raw_outputs_20261204.zip`; `raw_file` gives each assessment's path in it.

## assessments.tsv

| Column | Description |
|---|---|
| `pair_id` | `GENE-MESHID` |
| `gene` | HGNC symbol of the target |
| `indication_mesh_id`, `indication_mesh_term` | Indication as a MeSH descriptor |
| `pair_set` | `benchmark` or `post_cutoff` |
| `post_cutoff_group` | Post-cutoff pairs only: `validation` (the 1,711-pair test set), `in_development` (still in Phase I–III), `other` |
| `run` | `streaming` or `batch` (API used) |
| `primary_run` | `True` for the assessment used in the main analyses (benchmark: streaming run; post-cutoff: the single run) |
| `model`, `query_date` | Model snapshot and date (UTC) the response was created |
| `verdict` | Very Strong, Strong, Moderate, Weak or Insufficient (one-point bands of ICES) |
| `ICES`, `HGC`, `BIO_COH`, `FUNC_ANIMAL`, `CONSISTENCY` | Integrated score and the four sub-scores (0–6) |
| `genetically_supported` | `True` if the verdict is Strong or Very Strong (ICES ≥ 4) |
| `rationale` | The model's integration summary |
| `notes` | The model's closing notes |
| `n_claims`, `n_citations` | Claims and citations in the assessment |
| `citations_removed`, `citations_repaired`, `citations_flagged` | Citation counts by verification result (the rest are verified) |
| `condition_check` | `asked_condition`, or `different_condition` when the condition agent and judge found the model assessed another disease |
| `verdict_after_verification` | Verdict after the fixed adjudication rules (changes only for `different_condition`) |
| `hgc_claim_backed` | At least one human-genetics claim is backed by a retrieved record about both the target and the indication |
| `human_curation_supported` | Genetic support under the rule of Minikel et al. (benchmark: their labels; post-cutoff: their rule applied to their data) |
| `evidence_category` | Pairs supported by GPT-5 but not by human curation (benchmark, and post-cutoff validation set): Somatic; Germline, confirmed at the indication; Germline, related trait only; Germline, unconfirmed; Non-genetic |
| `borderline` | Benchmark only: `True` for the 247 pairs whose binary call differs between the two runs. For a stable label, use the mean ICES of the two runs |
| `raw_file` | Path of the raw API response in the raw-output archive |

## claims.tsv

| Column | Description |
|---|---|
| `claim_id` | `pair\|run\|section\|index`, with the verification pipeline's run label (`stream` or `batch`; all post-cutoff claims are labelled `stream`) |
| `pair_id`, `run`, `section`, `index` | Assessment, ICES section and position of the claim |
| `claim`, `citation_raw` | Claim text and citation as written by the model |
| `n_citations` | Citations parsed from `citation_raw` |
| `claim_support` | Claim-agent label after the GPT-5 audit: `supported`, `partially_supported`, `not_supported`, `contradicted`, `cannot_assess`; `not_run` where the claim agent was not applied (Batch-run assessments of benchmark pairs) |
| `evidence_after_verification` | What remains behind the claim after citation cleaning: `record_exists`, `gene_record`, `unverified_only`, `nothing_left` |
| `backed_by_target_and_indication_record` | A cited record concerns both the target and the indication |

## citations.tsv

| Column | Description |
|---|---|
| `claim_id`, `pair_id`, `run`, `section` | Claim the citation belongs to |
| `source_field` | Database the citation points to (`pubmed`, `doi`, `gwas`, `hpa`, `gtex`, `reactome`, `opentargets`, `mgi`, …) |
| `citation_raw` | Citation as written by the model |
| `kind` | `pmid`, `doi`, `gene_page`, `pathway`, `trait_page`, `search`, `home`, `list`, `other_url`, … |
| `lookup_status` | `resolved`, `not_found`, `not_a_record` (search or home page), `unchecked` (lookup not possible), `retracted`, `moved`, `no_citation` |
| `gene_relation` | Whether the record concerns the target gene |
| `verification` | `verified`, `repaired` (wrong numeric identifier rebuilt from the gene's HGNC record), `flagged` (cannot be verified), `removed` (provably wrong) |
| `reason` | Reason for the verification result |
| `identifier`, `url` | Identifier and URL after repair |
| `record_about_target_and_indication` | The record concerns both the target and the indication |

A flagged citation is not evidence that the claim is false: most errors are mistyped identifiers for real records.
