"""Ask hosted models the held-out questions through an OpenAI-compatible API.

Writes {"item_id", "output"} rows that `check.py --rows ... --outputs ...` scores, so hosted
models are graded exactly like the base and trained Inkling runs.

  OPENROUTER_API_KEY=... python -m entry.colorado_data.frontier_eval \
      --rows rows_test_strongprompt.jsonl --model openai/gpt-5 --out outputs/gpt-5.jsonl

Decoding is temperature 0. Rows already in --out are skipped, so a rerun resumes.
"""

from __future__ import annotations

import argparse
import json
import os
import sys
import time
from pathlib import Path

import requests

DEFAULT_BASE_URL = "https://openrouter.ai/api/v1"


def ask(base_url: str, key: str, model: str, messages: list[dict], max_tokens: int) -> str:
    """One chat completion, retried on rate limits and server errors."""
    for attempt in range(5):
        response = requests.post(
            f"{base_url}/chat/completions",
            headers={"Authorization": f"Bearer {key}"},
            json={"model": model, "messages": messages, "temperature": 0, "max_tokens": max_tokens},
            timeout=180,
        )
        if response.status_code in (429, 500, 502, 503, 504):
            time.sleep(2 ** attempt * 3)
            continue
        response.raise_for_status()
        content = response.json()["choices"][0]["message"].get("content") or ""
        return content.strip()
    raise RuntimeError(f"{model}: gave up after repeated rate limits or server errors")


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--rows", required=True, help="held-out rows; their system + user turns are sent")
    parser.add_argument("--model", required=True)
    parser.add_argument("--out", required=True)
    parser.add_argument("--base-url", default=os.environ.get("FRONTIER_BASE_URL", DEFAULT_BASE_URL))
    parser.add_argument("--max-tokens", type=int, default=1500)
    args = parser.parse_args(argv)

    key = os.environ.get("OPENROUTER_API_KEY") or os.environ.get("FRONTIER_API_KEY")
    if not key:
        print("set OPENROUTER_API_KEY (or FRONTIER_API_KEY)", file=sys.stderr)
        return 2

    out = Path(args.out)
    out.parent.mkdir(parents=True, exist_ok=True)
    done = set()
    if out.exists():
        done = {json.loads(line)["item_id"] for line in out.read_text(encoding="utf-8").splitlines() if line.strip()}

    rows = [json.loads(line) for line in Path(args.rows).read_text(encoding="utf-8").splitlines() if line.strip()]
    with out.open("a", encoding="utf-8") as handle:
        for number, row in enumerate(rows, start=1):
            item_id = row["meta"]["item_id"]
            if item_id in done:
                continue
            turns = [m for m in row["messages"] if m["role"] in ("system", "user")]
            output = ask(args.base_url, key, args.model, turns, args.max_tokens)
            handle.write(json.dumps({"item_id": item_id, "output": output}, ensure_ascii=False) + "\n")
            handle.flush()
            print(f"{args.model}: {number}/{len(rows)}", flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
