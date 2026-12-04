"""
Item #6 -- simple one-sentence prompt baseline (Reviewer 2, comment 2).

Shared definition of the prompt, schema, and request so that the spot check and
the full 13k run are guaranteed to use an identical call.

Design principle: hold everything constant relative to the primary GPT-5 run
(code-zz/code/query_pooled_V21.py, result/pooled/) EXCEPT the prompt:
  * same model snapshot      : gpt-5-2025-08-07
  * same API                 : client.responses.create (non-batch)
  * same reasoning effort    : high  (summary="auto")
  * same verbosity           : high
  * same tool policy         : tools=[] (no web search / function calling)
  * same temperature         : default
  * structured output        : strict json_schema (as in the primary run), but
                               reduced to a single enum field
What changes:
  * NO developer message / rubric / evidence universe / leakage instructions
  * a single one-sentence user question with the five verdict options used by
    the primary pipeline (Very Strong / Strong / Moderate / Weak / Insufficient)
"""

MODEL = "gpt-5-2025-08-07"
REASONING_EFFORT = "high"
VERBOSITY = "high"

OPTIONS = ["Very Strong", "Strong", "Moderate", "Weak", "Insufficient"]

PROMPT_TEMPLATE = (
    "How strong is the genetic evidence that gene {target} plays a causal role "
    "in {indication}? Choose from the following options: "
    + ", ".join(OPTIONS) + "."
)

JSON_SCHEMA = {
    "type": "json_schema",
    "name": "simple_genetic_evidence_call",
    "strict": True,
    "schema": {
        "type": "object",
        "properties": {
            "answer": {"type": "string", "enum": OPTIONS},
        },
        "required": ["answer"],
        "additionalProperties": False,
    },
}

# Map to the same binary call used in the manuscript (ICES >= 4 <=> Strong / Very Strong)
SUPPORTED_LEVELS = {"Very Strong", "Strong"}
LEVEL_RANK = {"Insufficient": 0, "Weak": 1, "Moderate": 2, "Strong": 3, "Very Strong": 4}


def build_prompt(target: str, indication: str) -> str:
    return PROMPT_TEMPLATE.format(target=target, indication=indication)


def build_request(target: str, indication: str) -> dict:
    """Keyword arguments for client.responses.create (also used as Batch API body)."""
    return dict(
        model=MODEL,
        input=[{
            "role": "user",
            "content": [{"type": "input_text", "text": build_prompt(target, indication)}],
        }],
        text={"format": JSON_SCHEMA, "verbosity": VERBOSITY},
        reasoning={"effort": REASONING_EFFORT, "summary": "auto"},
        tools=[],
        store=True,
    )
