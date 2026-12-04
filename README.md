# TigerAI

Supplementary files for **TigerAI: An AI-powered genetic evidence platform to support clinical development**.

For the live TigerAI platform, please visit <https://tigerai.bio/>.

For the preprint, check out <https://doi.org/10.64898/2026.08.29.748046>.

## Supplementary files

| Path | Description |
|------|-------------|
| [`supplementary-file-1/`](supplementary-file-1/) | Supplementary code to run our prompt and replicate our results with the associated datasets. See its [readme](supplementary-file-1/readme.md) for setup and usage. |
| [`supplementary-file-2.md`](supplementary-file-2.md) | Safeguarding report for drug and trial information leakage during LLM inference. We provide detailed methodology and findings from our safety evaluation of the results. |
| [`supplementary-file-3/`](supplementary-file-3/) | Code for the analyses added in the revision: comparison with a one-sentence prompt, post-cutoff validation, pairs supported only by GPT-5, the agentic verification and adjudication workflow, the evidence graph, post-cutoff FDA approvals, and the build of the released assessments. See its [README](supplementary-file-3/README.md). |

## Released data

| Download | Contents |
|------|-------------|
| [`tigerai_assessments_20261204.zip`](https://tigerai-public-downloads.s3.us-east-2.amazonaws.com/tigerai_assessments_20261204.zip) | GPT-5 assessments of all 19,841 target–indication pairs (13,022 benchmark, 6,819 post-cutoff) with claims, citations and verification labels (CC BY 4.0) |
| [`tigerai_raw_outputs_20261204.zip`](https://tigerai-public-downloads.s3.us-east-2.amazonaws.com/tigerai_raw_outputs_20261204.zip) | All raw API responses (GPT-5 both runs and post-cutoff, GPT-4o, Gemini 3 Pro) |
| [`tigerai_evidence_vault_20261204.zip`](https://tigerai-public-downloads.s3.us-east-2.amazonaws.com/tigerai_evidence_vault_20261204.zip) | The evidence graph as an Obsidian vault (CC BY-SA 4.0); also browsable at <https://tigerai.bio/evidence/> |

To score your own target–indication pairs with your own OpenAI API key, use the batch pipeline at
<https://github.com/gcb-hub/tigerai-batch>.

### Contents of `supplementary-file-1/`

| Path | Description |
|------|-------------|
| `code/query_gpt4o.py` | Query script for GPT-4o |
| `code/query_gpt5.py` | Query script for GPT-5 (configurable reasoning effort and verbosity) |
| `code/query_gpt5_batch.py` | Query script for GPT-5 via the OpenAI Batch API |
| `data/pp_13k.tsv` | 13,022 target-indication pairs used in the study |
| `data/test.tsv` | 5 target-indication pairs for testing |
| `prompt-and-schema.md` | The verbatim developer prompt and JSON schema |
| `requirements` | Python dependencies |

To download all files as a single archive, use **Code → Download ZIP** on this repository page.
