"""
Full-scale run (13,022 T-I pairs) of the simple one-sentence prompt via the OpenAI Batch API.

Request bodies come from simple_prompt.build_request(), the same function used by the
spot check, so the prompt and settings are identical to the streaming spot check apart
from the API channel.

Idempotent driver -- safe to re-run at any time; all state lives in <out>/batch_state.json:
  python 04_batch.py run    --data data/pp_13k.tsv --out <out>   # prepare + submit + poll + collect + retry
  python 04_batch.py status --out <out>                          # one-shot status print

Behaviour
  * splits pending pairs into chunks (default 3,000 requests) -> one batch per chunk
  * polls every --poll seconds; when a batch ends (completed / expired / cancelled) downloads its
    output + error files and writes <out>/raw/<GENE>-<MESH>.json (same layout as the spot check)
  * a pair counts as done only if the response is status=completed and parses to a valid option;
    anything else is retried in a new round (max --max-rounds rounds in total)
  * batches rejected for queue limits (token_limit_exceeded) are resubmitted later without
    counting as a round
  * spend guard: cost is estimated from returned token usage, calibrated on the spot check
    ($2.45 billed for 100 standard-API calls) and halved for the Batch API; no new submission is
    made if (spent + projected) would exceed --ceiling-usd (default $200)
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
from simple_prompt import OPTIONS, build_prompt, build_request  # noqa: E402

# calibration from the spot check: $2.45 billed for 8,791 input + 241,948 output tokens (standard API)
SPOT_BILLED_USD = 2.45
SPOT_COST_UNITS = 241948 + 8791 / 8          # output-token equivalents (input priced at 1/8 of output)
USD_PER_UNIT_BATCH = SPOT_BILLED_USD / SPOT_COST_UNITS / 2
EST_USD_PER_QUERY_BATCH = 0.0105             # from spot check, population-weighted, batch price
TERMINAL = {"completed", "expired", "cancelled", "failed"}


def log(msg):
    print(f"[{datetime.now():%Y-%m-%d %H:%M:%S}] {msg}", flush=True)


def safe(s):
    return "".join(c for c in s if c.isalnum() or c in "-_")


def raw_name(row):
    return f"{safe(row['gene'])}-{safe(row['indication_mesh_id'])}.json"


class Runner:
    def __init__(self, args):
        self.a = args
        self.out = Path(args.out)
        self.raw = self.out / "raw"
        self.raw.mkdir(parents=True, exist_ok=True)
        (self.out / "batch_files").mkdir(exist_ok=True)
        self.state_f = self.out / "batch_state.json"
        self.state = json.loads(self.state_f.read_text()) if self.state_f.exists() else {"batches": [], "spent_usd": 0.0}
        self.client = OpenAI(max_retries=6, timeout=600)
        if args.data:
            df = pd.read_csv(args.data, sep="\t", usecols=["uid", "gene", "indication_mesh_id", "indication_mesh_term"])
            assert df.uid.is_unique
            self.pairs = df.set_index("uid", drop=False)

    def save(self):
        tmp = self.state_f.with_suffix(".tmp")
        tmp.write_text(json.dumps(self.state, indent=2))
        tmp.rename(self.state_f)

    # ---------------------------------------------------------------- bookkeeping
    def done_uids(self):
        return {u for u, r in self.pairs.iterrows() if (self.raw / raw_name(r)).exists()}

    def inflight_uids(self):
        s = set()
        for b in self.state["batches"]:
            if not b.get("collected"):
                s.update(b["uids"])
        return s

    def attempt_counts(self):
        c = {}
        for b in self.state["batches"]:
            if b.get("counts_as_round", True):
                for u in b["uids"]:
                    c[u] = c.get(u, 0) + 1
        return c

    # ---------------------------------------------------------------- submit
    def submit(self, uids, rnd, chunk):
        name = f"round{rnd}_chunk{chunk:02d}"
        path = self.out / "batch_files" / f"{name}.jsonl"
        with open(path, "w") as f:
            for u in uids:
                r = self.pairs.loc[u]
                f.write(json.dumps({"custom_id": u, "method": "POST", "url": "/v1/responses",
                                    "body": build_request(r["gene"], r["indication_mesh_term"])}) + "\n")
        fo = self.client.files.create(file=open(path, "rb"), purpose="batch")
        bt = self.client.batches.create(input_file_id=fo.id, endpoint="/v1/responses", completion_window="24h",
                                        metadata={"project": "item-06-simple-prompt", "name": name})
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
        retry_ok = [u for u in pending if att.get(u, 0) < self.a.max_rounds]
        exhausted = len(pending) - len(retry_ok)
        if exhausted:
            log(f"{exhausted} pairs exhausted {self.a.max_rounds} rounds; not resubmitting")
        if not retry_ok:
            return
        projected = self.state["spent_usd"] + len(retry_ok) * EST_USD_PER_QUERY_BATCH * 1.2
        if projected > self.a.ceiling_usd:
            log(f"SPEND GUARD: spent ${self.state['spent_usd']:.2f} + {len(retry_ok)} requests would exceed "
                f"${self.a.ceiling_usd:.0f}; NOT submitting. Raise --max-usd to proceed.")
            self.state["guard_tripped"] = True
            self.save()
            return
        rnd = 1 + max([b["round"] for b in self.state["batches"]], default=0) if self.state["batches"] else 1
        for i in range(0, len(retry_ok), self.a.chunk):
            self.submit(retry_ok[i:i + self.a.chunk], rnd, i // self.a.chunk + 1)

    # ---------------------------------------------------------------- collect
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
                resp = (rec.get("response") or {})
                body = resp.get("body") or {}
                u = body.get("usage") or {}
                usd += ((u.get("input_tokens", 0)) / 8 + u.get("output_tokens", 0)) * USD_PER_UNIT_BATCH
                answer = None
                if resp.get("status_code") == 200 and body.get("status") == "completed":
                    txt = "".join(c.get("text", "") for o in body.get("output", []) if o.get("type") == "message"
                                  for c in o.get("content", []) if c.get("type") == "output_text")
                    try:
                        answer = json.loads(txt)["answer"]
                    except Exception:  # noqa: BLE001
                        answer = None
                if answer in OPTIONS:
                    r = self.pairs.loc[uid]
                    out = {"metadata": {"uid": uid, "target_symbol": r["gene"], "indication_name": r["indication_mesh_term"],
                                        "mesh": r["indication_mesh_id"], "prompt": build_prompt(r["gene"], r["indication_mesh_term"]),
                                        "batch_id": b["batch_id"], "batch_name": b["name"],
                                        "timestamp": datetime.now().isoformat()},
                           "response": body}
                    (self.raw / raw_name(r)).write_text(json.dumps(out, indent=2, ensure_ascii=False))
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
                # queue-limit rejection: requests were never run -> do not count as an attempt
                b["counts_as_round"] = False if codes & {"token_limit_exceeded", "request_limit_exceeded"} else True
                if b["counts_as_round"]:
                    self.state["fatal"] = f"{b['name']} failed validation: {errs}"
            elif bt.status in TERMINAL:
                self.collect(b, bt)
        self.save()

    def status_line(self):
        parts = [f"{b['name']}:{b['status']}({b.get('progress')})" for b in self.state["batches"] if not b.get("collected")]
        return (f"done {len(self.done_uids())}/{len(self.pairs)} | est spend ${self.state['spent_usd']:.2f} | "
                f"active: {', '.join(parts) or 'none'}")

    def run(self):
        while True:
            self.poll()
            if self.state.get("fatal"):
                log(f"FATAL (needs user): {self.state['fatal']}")
                return
            self.submit_pending()
            log(self.status_line())
            if not self.inflight_uids():
                n_done = len(self.done_uids())
                log(f"FINISHED: {n_done}/{len(self.pairs)} pairs with valid answers; est spend ${self.state['spent_usd']:.2f}")
                return
            time.sleep(self.a.poll)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("cmd", choices=["run", "status"])
    ap.add_argument("--data", default="data/pp_13k.tsv")
    ap.add_argument("--out", required=True)
    ap.add_argument("--chunk", type=int, default=3000)
    ap.add_argument("--poll", type=int, default=300)
    ap.add_argument("--max-rounds", type=int, default=3)
    ap.add_argument("--ceiling-usd", type=float, default=200.0)
    a = ap.parse_args()
    r = Runner(a)
    if a.cmd == "status":
        r.poll()
        log(r.status_line())
    else:
        r.run()


if __name__ == "__main__":
    main()
