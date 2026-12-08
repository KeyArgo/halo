"""Deterministic 100-row training-data quality audit (mirroring judge review).

Samples N rows (default 100, seeded) from a training JSONL file, validates every
row with the strict local quote-and-cite / refusal checker, and outputs a JSON
report with aggregate pass rates and per-row diagnostics for manual spot-check.
"""

from __future__ import annotations

import argparse
import json
import random
from collections import Counter
from pathlib import Path
from typing import Any

from .check import check_row, parse_passages


def read_jsonl(path: Path) -> list[dict[str, Any]]:
    rows: list[dict[str, Any]] = []
    with path.open(encoding="utf-8") as fh:
        for line in fh:
            line = line.strip()
            if line:
                rows.append(json.loads(line))
    return rows


def _msg(row: dict[str, Any], role: str) -> str:
    for m in row.get("messages") or []:
        if m.get("role") == role:
            return str(m.get("content") or "")
    return ""


def audit_sample(
    rows: list[dict[str, Any]],
    sample_size: int = 100,
    seed: int = 42,
) -> dict[str, Any]:
    rng = random.Random(seed)
    n = min(sample_size, len(rows))
    sampled = rng.sample(rows, n)

    kind_counts: Counter[str] = Counter()
    variant_counts: Counter[str] = Counter()
    fail_reasons: Counter[str] = Counter()
    passed = 0
    items: list[dict[str, Any]] = []

    for row in sampled:
        meta = row.get("meta") or {}
        kind = str(meta.get("kind") or "unknown")
        variant = str(meta.get("variant") or "original")
        kind_counts[kind] += 1
        variant_counts[variant] += 1

        user = _msg(row, "user")
        assistant = _msg(row, "assistant")
        res = check_row(row, style="grounded")
        ok = res.get("verdict") == "PASS"
        reasons = list(res.get("reasons") or [])
        if ok:
            passed += 1
        else:
            for r in reasons:
                fail_reasons[r] += 1

        passages = parse_passages(user)
        q_line = user.split("\n\nPassages:")[0].replace("Question:", "").strip()
        items.append(
            {
                "item_id": meta.get("item_id"),
                "case_id": meta.get("case_id"),
                "kind": kind,
                "variant": variant,
                "passage_count": len(passages),
                "ok": ok,
                "reasons": reasons,
                "question": q_line[:240],
                "assistant_excerpt": assistant[:320],
            }
        )

    return {
        "sample_size": n,
        "seed": seed,
        "total_rows": len(rows),
        "passed": passed,
        "failed": n - passed,
        "pass_rate": round(passed / n, 4) if n else 0.0,
        "kind_counts": dict(kind_counts),
        "variant_counts": dict(variant_counts),
        "fail_reasons": dict(fail_reasons),
        "items": items,
    }


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--train", required=True, help="Training JSONL path")
    parser.add_argument("--n", type=int, default=100, help="Sample size")
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--out", help="Output JSON report path")
    args = parser.parse_args(argv)

    rows = read_jsonl(Path(args.train))
    report = audit_sample(rows, sample_size=args.n, seed=args.seed)
    summary = {k: v for k, v in report.items() if k != "items"}
    if args.out:
        out_path = Path(args.out)
        out_path.parent.mkdir(parents=True, exist_ok=True)
        out_path.write_text(json.dumps(report, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
    print(json.dumps(summary, indent=2, ensure_ascii=False))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
