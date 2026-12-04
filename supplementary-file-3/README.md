# Supplementary file 3: code for the revision analyses

Code for the analyses added in the revised manuscript. Each folder holds the scripts of one analysis, numbered in the
order they run. Folder names are kept as they were during the analysis, because the scripts refer to one another by
these paths.

| Folder | Analysis | Manuscript |
|---|---|---|
| `revision/item-06/` | Comparison with a one-sentence prompt on the same model | Section 3; Supplementary Methods 6; Supplementary Table ST |
| `revision/item-05/` | Validation on pairs whose outcome was recorded after the GPT-5 knowledge cutoff | Section 3; Supplementary Methods 7; Supplementary Table SU |
| `revision/item-07/` | Pairs supported only by GPT-5, by evidence category | Section 3; Supplementary Methods 8; Supplementary Note SS; Supplementary Table SR |
| `revision/item-03/` | Agentic verification and adjudication workflow, GPT-5 audit, run-to-run agreement | Section 7; Supplementary Methods 9; Supplementary Table SW; Supplementary Note SQ |
| `revision/item-04/` | Independent database check, clinical layer and evidence graph | Section 7; Supplementary Methods 10; Supplementary Table SV; Supplementary Data X |
| `revision/item-01/` | First FDA approvals after the knowledge cutoff; IgA nephropathy panel | Section 6; Supplementary Table SX; Supplementary Notes SY and SZ |
| `revision/release/` | Builds the released table of the 19,841 assessments (`README_release.md` is its data dictionary) | Data and Code Availability |

## Setup

Run every script from the folder that contains `revision/` (this folder), for example
`python revision/item-03/code/01_extract.py`.

- Python 3.9 or later with `pandas`, `numpy`, `requests`, `openai`, `openpyxl`, `tabulate` and (for
  `item-04/code/05a_fda_labels.py`) `ijson`.
- R with `data.table`, `dplyr`, `tidyr`, `glue`, `binom` and `DescTools`.
- Only the steps that call the OpenAI API are billed: the scoring runs in `item-05` and `item-06` (they read
  `OPENAI_API_KEY` from the environment) and, in `item-03`, the condition, judge and claim agents and the GPT-5 audit
  (`batch_runner.py` reads the key from a file named `env` in this folder, as `OPENAI_API_KEY=...`). The record
  lookups in `item-03` are free; they read optional `NCBI_API_KEY`, `OPENALEX_API_KEY` and `OMIM_API_KEY` from
  `revision/item-03/.env` and cache every response.
- `code-zz/code/query_pooled.py` is the GPT-5 query script of the manuscript, from which `item-05` builds its
  requests. `supplementary-file-1/code/query_gpt5.py` is the same script with the reasoning effort and verbosity as
  options.

## Inputs that are not in this repository

- GPT-5 responses. All raw API responses are in
  <https://tigerai-public-downloads.s3.us-east-2.amazonaws.com/tigerai_raw_outputs_20261204.zip>. The scripts read the
  benchmark streaming run from `result/pooled/`, the benchmark Batch run from `result/batch/` and the post-cutoff
  pairs from `result/citeline-latest-01222026/` (one `GENE-MESHID.json` file per pair).
- The repository of Minikel et al. (2024), <https://github.com/ericminikel/genetic_support>, unpacked as
  `genetic_support-main/`. It provides the benchmark pairs, their development outcomes, the human-curated genetic
  support and the MeSH similarity matrix.
- Citeline. The post-cutoff pairs and their outcomes (`item-05`, `item-01`) come from a November 2026 Citeline
  extraction under licence, which we cannot redistribute. These scripts read it from `../pg-1`, our processing
  pipeline for that extraction. The released assessments include every post-cutoff pair with its GPT-5 assessment and
  verification labels, but not its outcome.
- Reference files for the verification workflow, in `revision/item-03/reference/`: the HGNC complete set, the MGI
  reports `MRK_List2.rpt` and `HOM_MouseHumanSequence.rpt`, the EFO, HPO and MONDO ontologies (`.obo`) and Reactome's
  UniProt-to-pathway mapping. All are public downloads.
- The evidence graph is written to `../GCBHub-V2/evidence-graph/`, the data folder of the TigerAI web application.
  The benchmark pair table it reads, `pp_13k.tsv`, is also in `supplementary-file-1/data/`.

## Outputs

The results of these scripts are released as data rather than as code output:

- the 19,841 assessments with their claims, citations and verification labels:
  <https://tigerai-public-downloads.s3.us-east-2.amazonaws.com/tigerai_assessments_20261204.zip>
- the evidence graph as an Obsidian vault (Supplementary Data X):
  <https://tigerai-public-downloads.s3.us-east-2.amazonaws.com/tigerai_evidence_vault_20261204.zip>, also browsable at
  <https://tigerai.bio/evidence/>
