"""
Item #5 -- GPT-5 ICES queries for post-cutoff T-I pairs via the OpenAI Batch API.

Request bodies come from ices_request.build_request(), which captures the exact call made by the
manuscript's primary script (code-zz/code/query_pooled.py), so the prompt, schema and
settings are identical to result/pooled/ and result/citeline-latest-01222026/
(verified: identical input_tokens on 50/50 random stored results via the token-count endpoint).

Adapted from revision/item-06/code/04_batch.py. Idempotent; all state in <out>/batch_state.json:
  python 02_batch.py run    --data data/pilot.tsv --out results/pilot --ceiling-usd 10
  python 02_batch.py run    --data data/post_cutoff_pairs.tsv --only-missing --out results/full --ceiling-usd 260
  python 02_batch.py status --data ... --out ...

  * a pair is done when <out>/raw/<GENE>-<MESH>.json exists (status=completed and the ICES JSON
    parses with a valid verdict); anything else is retried, up to --max-rounds rounds
  * batches rejected for queue limits (token_limit_exceeded) are resubmitted without counting as a round
  * spend guard: cost estimated from returned token usage, calibrated on the item #6 spot check
    ($2.45 billed for 8,791 input + 241,948 output tokens, standard API; input priced at 1/8 of
    output) and halved for the Batch API. No new submission if spent + projected > --ceiling-usd.
    The estimate is re-calibrated from the pilot's billed amount before the full run.
"""
import argparse
import json
import sys
import time
from datetime import datetime
from pathlib import Path

import pandas as pd
from openai import OpenAI

sys.path.insert(0, str(Path(__file__).resolve().parent))
from ices_request import build_request, parse_answer  # noqa: E402

SPOT_BILLED_USD = 2.45
SPOT_COST_UNITS = 241948 + 8791 / 8
USD_PER_UNIT_BATCH = SPOT_BILLED_USD / SPOT_COST_UNITS / 2
EST_USD_PER_QUERY_BATCH = 0.0665   # measured in the 2026-11-18 pilot (12.8k output tokens/query), same calibration
TERMINAL = {"completed", "expired", "cancelled", "failed"}


def log(msg):
    print(f"[{datetime.now():%Y-%m-%d %H:%M:%S}] {msg}", flush=True)


class Runner:
    def __init__(self, a):
        self.a = a
        self.out = Path(a.out)
        self.raw = self.out / "raw"
        self.raw.mkdir(parents=True, exist_ok=True)
        (self.out / "batch_files").mkdir(exist_ok=True)
        self.state_f = self.out / "batch_state.json"
        self.state = json.loads(self.state_f.read_text()) if self.state_f.exists() else {"batches": [], "spent_usd": 0.0}
        self.client = OpenAI(max_retries=6, timeout=600)
        df = pd.read_csv(a.data, sep="\t", keep_default_na=False)
        if a.only_missing:
            df = df[df.existing_result == ""]
        assert df.uid.is_unique
        self.pairs = df.set_index("uid", drop=False)
        log(f"{len(self.pairs)} pairs in scope; est ${EST_USD_PER_QUERY_BATCH:.4f}/query (batch)")

    def save(self):
        tmp = self.state_f.with_suffix(".tmp")
        tmp.write_text(json.dumps(self.state, indent=2))
        tmp.rename(self.state_f)

    def done_uids(self):
        return {u for u, r in self.pairs.iterrows() if (self.raw / r["raw_name"]).exists()}

    def inflight_uids(self):
        return {u for b in self.state["batches"] if not b.get("collected") for u in b["uids"]}

    def attempt_counts(self):
        c = {}
        for b in self.state["batches"]:
            if b.get("counts_as_round", True):
                for u in b["uids"]:
                    c[u] = c.get(u, 0) + 1
        return c

    def submit(self, uids, rnd, chunk):
        name = f"round{rnd}_chunk{chunk:02d}"
        path = self.out / "batch_files" / f"{name}.jsonl"
        with open(path, "w") as f:
            for u in uids:
                r = self.pairs.loc[u]
                body = build_request(r["gene"], r["indication_mesh_term"], r["indication_mesh_id"])
                f.write(json.dumps({"custom_id": u, "method": "POST", "url": "/v1/responses", "body": body}) + "\n")
        fo = self.client.files.create(file=open(path, "rb"), purpose="batch")
        bt = self.client.batches.create(input_file_id=fo.id, endpoint="/v1/responses", completion_window="24h",
                                        metadata={"project": "item-05-post-cutoff-ices", "name": name})
        self.state["batches"].append(dict(name=name, round=rnd, batch_id=bt.id, input_file_id=fo.id,
                                          uids=list(uids), status=bt.status, collected=False,
                                          submitted=datetime.now().isoformat()))
        self.save()
        log(f"submitted {name}: {len(uids)} requests -> {bt.id}")

    def submit_pending(self):
        done, inflight = self.done_uids(), self.inflight_uids()
        pending = [u for u in self.pairs.index if u not in done and u not in inflight]
        if not pending:
            return
        att = self.attempt_counts()
        ok = [u for u in pending if att.get(u, 0) < self.a.max_rounds]
        if len(pending) > len(ok):
            log(f"{len(pending) - len(ok)} pairs exhausted {self.a.max_rounds} rounds; not resubmitting")
        if not ok:
            return
        projected = self.state["spent_usd"] + len(ok) * EST_USD_PER_QUERY_BATCH * 1.2
        if projected > self.a.ceiling_usd:
            log(f"SPEND GUARD: spent ${self.state['spent_usd']:.2f} + {len(ok)} requests would exceed "
                f"${self.a.ceiling_usd:.0f}; NOT submitting. Raise --max-usd to proceed.")
            self.state["guard_tripped"] = True
            self.save()
            return
        rnd = 1 + max((b["round"] for b in self.state["batches"]), default=0)
        for i in range(0, len(ok), self.a.chunk):
            self.submit(ok[i:i + self.a.chunk], rnd, i // self.a.chunk + 1)

    def collect(self, b, bt):
        n_ok = n_bad = 0
        usd = 0.0
        bad_path = self.out / "batch_files" / f"{b['name']}_invalid.jsonl"
        for fid, kind in ((bt.output_file_id, "output"), (bt.error_file_id, "error")):
            if not fid:
                continue
            content = self.client.files.content(fid).read()
            (self.out / "batch_files" / f"{b['name']}_{kind}.jsonl").write_bytes(content)
            for line in content.decode().splitlines():
                if not line.strip():
                    continue
                rec = json.loads(line)
                uid = rec["custom_id"]
                resp = rec.get("response") or {}
                body = resp.get("body") or {}
                u = body.get("usage") or {}
                usd += (u.get("input_tokens", 0) / 8 + u.get("output_tokens", 0)) * USD_PER_UNIT_BATCH
                ans = parse_answer(body) if resp.get("status_code") == 200 else None
                if ans is not None:
                    r = self.pairs.loc[uid]
                    out = {"metadata": {"uid": uid, "target_symbol": r["gene"], "indication_name": r["indication_mesh_term"],
                                        "mesh": r["indication_mesh_id"], "timestamp": datetime.now().isoformat(),
                                        "source": "batch_api", "prompt": "code-zz/code/query_pooled.py",
                                        "batch_id": b["batch_id"], "batch_name": b["name"]},
                           "response": body}
                    (self.raw / r["raw_name"]).write_text(json.dumps(out, indent=2, ensure_ascii=False))
                    n_ok += 1
                else:
                    with open(bad_path, "a") as f:
                        f.write(line.rstrip("\n") + "\n")
                    n_bad += 1
        b.update(collected=True, n_ok=n_ok, n_invalid=n_bad, est_usd=round(usd, 4),
                 request_counts=bt.request_counts.model_dump() if bt.request_counts else None)
        self.state["spent_usd"] = round(self.state["spent_usd"] + usd, 4)
        self.save()
        log(f"collected {b['name']} ({bt.status}): ok={n_ok} invalid/failed={n_bad} est=${usd:.2f}; "
            f"total est spend ${self.state['spent_usd']:.2f}")

    def poll(self):
        for b in self.state["batches"]:
            if b.get("collected"):
                continue
            bt = self.client.batches.retrieve(b["batch_id"])
            b["status"] = bt.status
            rc = bt.request_counts
            b["progress"] = f"{rc.completed}+{rc.failed}/{rc.total}" if rc else None
            if bt.status == "failed":
                errs = [e.model_dump() for e in (bt.errors.data if bt.errors else [])]
                b["errors"] = errs
                codes = {e.get("code") for e in errs}
                log(f"{b['name']} FAILED at validation: {errs}")
                b["collected"] = True
                b["counts_as_round"] = not (codes & {"token_limit_exceeded", "request_limit_exceeded"})
                if b["counts_as_round"]:
                    self.state["fatal"] = f"{b['name']} failed validation: {errs}"
            elif bt.status in TERMINAL:
                self.collect(b, bt)
        self.save()

    def status_line(self):
        act = [f"{b['name']}:{b['status']}({b.get('progress')})" for b in self.state["batches"] if not b.get("collected")]
        return (f"done {len(self.done_uids())}/{len(self.pairs)} | est spend ${self.state['spent_usd']:.2f} | "
                f"active: {', '.join(act) or 'none'}")

    def run(self):
        while True:
            self.poll()
            if self.state.get("fatal"):
                log(f"FATAL (needs user): {self.state['fatal']}")
                return
            self.submit_pending()
            log(self.status_line())
            if not self.inflight_uids():
                log(f"FINISHED: {len(self.done_uids())}/{len(self.pairs)} valid; est spend ${self.state['spent_usd']:.2f}")
                return
            time.sleep(self.a.poll)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("cmd", choices=["run", "status"])
    ap.add_argument("--data", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--only-missing", action="store_true", help="skip pairs that already have an existing_result")
    ap.add_argument("--chunk", type=int, default=1500)
    ap.add_argument("--poll", type=int, default=120)
    ap.add_argument("--max-rounds", type=int, default=3)
    ap.add_argument("--ceiling-usd", type=float, required=True)
    a = ap.parse_args()
    r = Runner(a)
    if a.cmd == "status":
        r.poll()
        log(r.status_line())
    else:
        r.run()


if __name__ == "__main__":
    main()
