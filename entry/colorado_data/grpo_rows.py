"""Turn sampled completions into offline-GRPO rows with checker rewards."""

from __future__ import annotations

import argparse
import json
from pathlib import Path
from typing import Any

from .check import _row_passages, classify, invented_authority

REWARDS = {
    "answer_hit": 1.0,
    "refusal_hit": 1.0,
    "distractor_cite": -0.5,  # a wrong-passage cite must never pay
    "invalid": 0.0,
    "false_refusal": -0.5,
    "false_answer": -0.5,
}


def _score(label: str, output: str, row: dict[str, Any]) -> float:
    """Map a classifier label to a reward; a named outside authority overrides to -1.0."""
    if invented_authority(output, _row_passages(row)):
        return -1.0
    return REWARDS.get(label, 0.0)


def reward(output: str, row: dict[str, Any]) -> float:
    """Score one completion against its grounded row."""
    return _score(classify(output, row, style="grounded"), output, row)


def _read_jsonl(path: str | Path) -> list[dict[str, Any]]:
    with Path(path).open(encoding="utf-8") as handle:
        return [json.loads(line) for line in handle if line.strip()]


def _write_jsonl(path: str | Path, rows: list[dict[str, Any]]) -> None:
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8") as handle:
        for row in rows:
            handle.write(json.dumps(row, ensure_ascii=False) + "\n")


def _prompt(row: dict[str, Any]) -> list[dict[str, Any]]:
    return [
        message
        for message in row.get("messages") or []
        if message.get("role") in ("system", "user")
    ]


def build(
    rows_path: str | Path,
    samples_path: str | Path,
    out_path: str | Path,
    keep_flat: bool = False,
) -> dict[str, Any]:
    """Join samples to rows by meta.item_id and write one offline-GRPO group per prompt.

    A group whose rewards are all equal is dropped unless ``keep_flat`` is set,
    since it carries no advantage.
    """
    rows = {
        (row.get("meta") or {}).get("item_id"): row for row in _read_jsonl(rows_path)
    }
    samples = _read_jsonl(samples_path)

    groups_in = 0
    groups_kept = 0
    completions_seen = 0
    rewards_sum = 0.0
    invented = 0
    label_counts: dict[str, int] = {}
    out_rows: list[dict[str, Any]] = []

    for sample in samples:
        row = rows.get(sample.get("item_id"))
        if row is None:
            continue
        completions = sample.get("completions") or []
        if not completions:
            continue
        groups_in += 1

        rewards: list[float] = []
        for completion in completions:
            label = classify(completion, row, style="grounded")
            value = _score(label, completion, row)
            rewards.append(value)
            completions_seen += 1
            rewards_sum += value
            label_counts[label] = label_counts.get(label, 0) + 1
            if value == -1.0:
                invented += 1

        if len(set(rewards)) == 1 and not keep_flat:
            continue
        groups_kept += 1
        out_rows.append(
            {
                "prompt": _prompt(row),
                "completions": [
                    [{"role": "assistant", "content": completion}]
                    for completion in completions
                ],
                "rewards": rewards,
            }
        )

    _write_jsonl(out_path, out_rows)
    return {
        "groups_in": groups_in,
        "groups_kept": groups_kept,
        "mean_reward": rewards_sum / completions_seen if completions_seen else 0.0,
        "label_shares": {
            label: count / completions_seen
            for label, count in sorted(label_counts.items())
        },
        "invented_authority_share": (
            invented / completions_seen if completions_seen else 0.0
        ),
        "completions": completions_seen,
    }


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--rows", required=True)
    parser.add_argument("--samples", required=True)
    parser.add_argument("--out", required=True)
    parser.add_argument("--keep-flat", action="store_true")
    args = parser.parse_args(argv)

    stats = build(args.rows, args.samples, args.out, args.keep_flat)
    print(json.dumps(stats))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
