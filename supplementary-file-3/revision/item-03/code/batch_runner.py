"""BILLED — generic OpenAI Batch API runner for a folder of request bodies (item #3).

  python batch_runner.py run    <dir> [--chunk 5000] [--max-requests N]   # submit, poll, collect, retry once
  python batch_runner.py status <dir>

<dir>/requests/<id>.json  ->  <dir>/raw/<id>.json  ({"response": <Responses API object>, ...}, same layout as the
standard-API pilots). State: <dir>/batch_state.json. Requests that already have a raw file are never re-sent.
--max-requests is a hard guard: the run refuses to start if more requests than that are pending.
"""
import argparse
import json
import os
import sys
import time
from datetime import datetime
from pathlib import Path

from common import PROJECT

TERMINAL = {"completed", "expired", "cancelled", "failed"}


def log(m):
    print(f"[{datetime.now():%H:%M:%S}] {m}", flush=True)


def client():
    for line in open(PROJECT / "env"):
        if line.startswith("OPENAI_API_KEY="):
            os.environ["OPENAI_API_KEY"] = line.split("=", 1)[1].strip()
    from openai import OpenAI
    return OpenAI()


def load_state(d):
    p = d / "batch_state.json"
    return json.loads(p.read_text()) if p.exists() else {"batches": [], "failed": {}}


def save_state(d, st):
    (d / "batch_state.json").write_text(json.dumps(st, indent=1))


def pending(d, st):
    done = {p.stem for p in (d / "raw").glob("*.json")}
    inflight = {i for b in st["batches"] if b["status"] not in TERMINAL for i in b["ids"]}
    return [p for p in sorted((d / "requests").glob("*.json"))
            if p.stem not in done and p.stem not in inflight and st["failed"].get(p.stem, 0) < 2]


def submit(c, d, st, reqs, chunk):
    for i in range(0, len(reqs), chunk):
        part = reqs[i:i + chunk]
        n = len(st["batches"])
        f = d / f"batch_input_{n:03d}.jsonl"
        with open(f, "w") as fh:
            for p in part:
                fh.write(json.dumps({"custom_id": p.stem, "method": "POST", "url": "/v1/responses",
                                     "body": json.loads(p.read_text())}) + "\n")
        fo = c.files.create(file=open(f, "rb"), purpose="batch")
        bt = c.batches.create(input_file_id=fo.id, endpoint="/v1/responses", completion_window="24h")
        st["batches"].append({"batch_id": bt.id, "status": bt.status, "ids": [p.stem for p in part],
                              "submitted": datetime.now().isoformat()})
        save_state(d, st)
        log(f"submitted batch {bt.id} with {len(part)} requests")


def collect(c, d, st, b, bt):
    (d / "raw").mkdir(exist_ok=True)
    ok = 0
    if bt.output_file_id:
        for line in c.files.content(bt.output_file_id).read().decode().splitlines():
            r = json.loads(line)
            body = (r.get("response") or {}).get("body")
            if r.get("error") or not body or body.get("status") != "completed":
                st["failed"][r["custom_id"]] = st["failed"].get(r["custom_id"], 0) + 1
                continue
            (d / "raw" / f"{r['custom_id']}.json").write_text(json.dumps(
                {"via": "batch", "batch_id": b["batch_id"], "response": body}))
            ok += 1
    if bt.error_file_id:
        for line in c.files.content(bt.error_file_id).read().decode().splitlines():
            r = json.loads(line)
            st["failed"][r["custom_id"]] = st["failed"].get(r["custom_id"], 0) + 1
    b["collected"] = ok
    log(f"batch {b['batch_id']} {bt.status}: {ok} collected")


def cmd_run(d, chunk, max_requests, poll, max_inflight=2):
    c, st = client(), load_state(d)
    todo = pending(d, st)
    if len(todo) > max_requests:
        sys.exit(f"refusing: {len(todo)} requests pending > --max-requests {max_requests}")
    log(f"{len(todo)} requests pending; chunk {chunk}, at most {max_inflight} batches in flight")
    while True:
        live = [b for b in st["batches"] if b["status"] not in TERMINAL]
        for b in live:
            bt = c.batches.retrieve(b["batch_id"])
            if bt.status != b["status"]:
                log(f"batch {b['batch_id']}: {bt.status} {bt.request_counts}")
            b["status"] = bt.status
            if bt.status in TERMINAL:
                rejected = bt.status == "failed" and not bt.output_file_id
                if rejected:   # e.g. enqueued-token limit: not the requests' fault, resubmit later
                    errs = getattr(bt.errors, "data", None) or []
                    log(f"batch {b['batch_id']} rejected ({[e.code for e in errs]}); will resubmit")
                    b["rejected"] = time.time()
                else:
                    collect(c, d, st, b, bt)
            save_state(d, st)
        live = [b for b in st["batches"] if b["status"] not in TERMINAL]
        todo = pending(d, st)
        cooling = any(time.time() - b.get("rejected", 0) < 600 for b in st["batches"] if b.get("rejected"))
        if todo and len(live) < max_inflight and len(st["batches"]) < 200 and not cooling:
            submit(c, d, st, todo[:chunk], chunk)
            continue
        if not live and (not todo or len(st["batches"]) >= 200):
            break
        time.sleep(poll)
    n_req = len(list((d / "requests").glob("*.json")))
    n_raw = len(list((d / "raw").glob("*.json")))
    log(f"finished: {n_raw}/{n_req} responses collected")


def cmd_status(d):
    st = load_state(d)
    for b in st["batches"]:
        print(b["batch_id"], b["status"], len(b["ids"]), b.get("collected", ""))


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("cmd", choices=["run", "status"])
    ap.add_argument("dir")
    ap.add_argument("--chunk", type=int, default=5000)
    ap.add_argument("--max-requests", type=int, required=False, default=0)
    ap.add_argument("--poll", type=int, default=60)
    a = ap.parse_args()
    d = Path(a.dir).resolve()
    cmd_run(d, a.chunk, a.max_requests, a.poll) if a.cmd == "run" else cmd_status(d)
