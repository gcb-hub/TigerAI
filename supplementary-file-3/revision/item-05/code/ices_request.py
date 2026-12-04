"""
Item #5 -- exact ICES request used by the manuscript's primary GPT-5 run.

NOTE (2026-11-18): the manuscript run used code-zz/code/query_pooled.py (unversioned), NOT
query_pooled_V21.py. Verified with the OpenAI input-token-count endpoint: query_pooled.py reproduces the
stored input_tokens exactly (e.g. 3,313 / 3,329 / 3,309), V21 gives +28 and V22 +6. V21 also has a
different evidence universe (adds ClinVar, PanelApp, Orphanet, ...). A first 50-pair pilot used V21 by
mistake; it is kept in results/pilot_V21_discarded/ and not used.

Rather than copying the ~3k-token developer prompt (and risking drift), this module loads
code-zz/code/query_pooled.py -- the script that produced result/pooled/ and the existing
post-cutoff results in result/citeline-latest-01222026/ -- and records the keyword arguments
its create_api_request() passes to client.responses.create(), using a stub client that never
calls the API. The captured kwargs are the Batch API request body.

Only change: model "gpt-5" -> pinned snapshot "gpt-5-2025-08-07" (what "gpt-5" resolved to
for every manuscript response; pinned so the alias cannot drift to a newer snapshot).
"""
import importlib.util
import json
from pathlib import Path

ROOT = Path(__file__).resolve().parents[3]
SCRIPT = ROOT / "code-zz" / "code" / "query_pooled.py"
MODEL = "gpt-5-2025-08-07"
VERDICTS = ["Very Strong", "Strong", "Moderate", "Weak", "Insufficient"]

_spec = importlib.util.spec_from_file_location("query_pooled", SCRIPT)
_src = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(_src)  # module body only defines functions (main() is guarded)


class _Capture:
    def __init__(self):
        self.kwargs = None
        self.responses = self

    def create(self, **kwargs):
        self.kwargs = kwargs
        return None


def build_request(target: str, indication: str, mesh: str) -> dict:
    cap = _Capture()
    _src.create_api_request(cap, target, indication, mesh)
    body = dict(cap.kwargs)
    assert body["model"] == "gpt-5", body["model"]
    body["model"] = MODEL
    return body


def parse_answer(body: dict):
    """Return the parsed ICES JSON from a Responses API body, or None if unusable."""
    if body.get("status") != "completed":
        return None
    txt = "".join(c.get("text", "") for o in body.get("output", []) if o.get("type") == "message"
                  for c in o.get("content", []) if c.get("type") == "output_text")
    try:
        j = json.loads(txt)
    except Exception:  # noqa: BLE001
        return None
    if j.get("verdict") not in VERDICTS or not isinstance(j.get("scores"), dict):
        return None
    return j


if __name__ == "__main__":
    b = build_request("A2M", "Brain Ischemia", "D002545")
    print(json.dumps({k: (v if k != "input" else f"<{len(v)} messages>") for k, v in b.items() if k != "text"}, indent=1))
    print("schema:", b["text"]["format"]["name"], "| verbosity:", b["text"]["verbosity"])
    print("developer chars:", len(b["input"][0]["content"][0]["text"]))
    print(b["input"][1]["content"][0]["text"])
