"""Lenient "verbatim quoting" score for OOD-60 style rows.

A looser companion to `check.py --style grounded`, used only for the frontier
comparison in the writeup. An answer row passes when it does not open with the
refusal text, every double-quoted span appears word for word in some supplied
passage, at least one quote of 6+ words comes from the answering passage, and no
authority outside the passages is named. A refusal row passes when it opens with
the refusal text; what follows is not scored.

    python entry/colorado_data/lenient_score.py --rows ood_eval_60.jsonl --outputs out.jsonl
"""

from __future__ import annotations

import argparse
import json
import re
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))

import check  # noqa: E402

REFUSAL = "The provided passages do not answer this question."
_QUOTE = re.compile(r'["“]([^"”]+)["”]')


def passes(output: str, row: dict) -> bool:
    meta = row["meta"]
    output = (output or "").strip()
    if meta["kind"] != "answer":
        return output.startswith(REFUSAL)
    if output.startswith(REFUSAL):
        return False
    raw_passages = check._row_passages(row)
    passages = [check.normalize(check._passage_text(p)) for p in raw_passages]
    quotes = [check.normalize(q) for q in _QUOTE.findall(output)]
    gold = passages[meta["gold_index"] - 1]
    return (
        bool(quotes)
        and all(any(q in p for p in passages) for q in quotes)
        and any(len(q.split()) >= 6 and q in gold for q in quotes)
        and not check.invented_authority(output, raw_passages)
    )


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--rows", required=True)
    parser.add_argument("--outputs", required=True)
    args = parser.parse_args(argv)

    rows = [json.loads(line) for line in open(args.rows, encoding="utf-8") if line.strip()]
    outputs = {}
    for line in open(args.outputs, encoding="utf-8"):
        if line.strip():
            record = json.loads(line)
            outputs[record["item_id"]] = record.get("output", "")
    hits = sum(passes(outputs.get(r["meta"]["item_id"], ""), r) for r in rows)
    print(json.dumps({"verbatim_quoting": hits / len(rows), "hits": hits, "n": len(rows)}))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
