"""
Run the simple one-sentence prompt for a set of T-I pairs (Responses API, concurrent).

Each pair is saved as <out>/raw/<gene>-<mesh>.json containing the metadata, the
exact prompt, wall-clock latency, and the full response (model_dump). Existing
files are skipped, so the script is safely resumable.

Usage (from repo root, OPENAI_API_KEY in environment):
  revision/item-06/.venv/bin/python revision/item-06/code/02_query_simple.py \
      --data revision/item-06/data/spotcheck_100.tsv \
      --out  revision/item-06/results/spotcheck_100 -w 20
"""
import argparse
import json
import sys
import time
from concurrent.futures import ThreadPoolExecutor, as_completed
from datetime import datetime
from pathlib import Path

import pandas as pd
from openai import OpenAI

sys.path.insert(0, str(Path(__file__).resolve().parent))
from simple_prompt import build_prompt, build_request  # noqa: E402


def safe(s: str) -> str:
    return "".join(c for c in s if c.isalnum() or c in "-_")


def run_one(client, row, raw_dir: Path):
    gene, ind, mesh = row["gene"], row["indication_mesh_term"], row["indication_mesh_id"]
    out = raw_dir / f"{safe(gene)}-{safe(mesh)}.json"
    if out.exists():
        return "skipped", gene, mesh, None
    t0 = time.time()
    try:
        resp = client.responses.create(**build_request(gene, ind))
    except Exception as e:  # noqa: BLE001
        return "error", gene, mesh, repr(e)
    rec = {
        "metadata": {
            "uid": row.get("uid", f"{gene}-{mesh}"),
            "target_symbol": gene,
            "indication_name": ind,
            "mesh": mesh,
            "prompt": build_prompt(gene, ind),
            "latency_sec": round(time.time() - t0, 2),
            "timestamp": datetime.now().isoformat(),
        },
        "response": resp.model_dump(),
    }
    tmp = out.with_suffix(".tmp")
    tmp.write_text(json.dumps(rec, indent=2, ensure_ascii=False))
    tmp.rename(out)
    return "success", gene, mesh, None


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--data", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("-w", "--workers", type=int, default=20)
    ap.add_argument("--limit", type=int, default=None, help="only the first N rows (smoke test)")
    args = ap.parse_args()

    df = pd.read_csv(args.data, sep="\t")
    if args.limit:
        df = df.head(args.limit)
    raw_dir = Path(args.out) / "raw"
    raw_dir.mkdir(parents=True, exist_ok=True)

    client = OpenAI(timeout=1800, max_retries=6)
    counts, errors = {}, []
    with ThreadPoolExecutor(max_workers=args.workers) as ex:
        futs = [ex.submit(run_one, client, r, raw_dir) for _, r in df.iterrows()]
        for i, f in enumerate(as_completed(futs), 1):
            status, gene, mesh, err = f.result()
            counts[status] = counts.get(status, 0) + 1
            if err:
                errors.append(f"{gene}-{mesh}\t{err}")
            print(f"[{i}/{len(df)}] {status:8s} {gene}-{mesh}" + (f"  {err}" if err else ""), flush=True)

    print("summary:", counts)
    (Path(args.out) / "run_log.txt").write_text(
        f"finished {datetime.now().isoformat()}\n{json.dumps(counts)}\n" + "\n".join(errors) + "\n"
    )


if __name__ == "__main__":
    main()
