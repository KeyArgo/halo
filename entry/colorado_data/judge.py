"""Independent LLM judge for legal correctness of quote-and-cite answers.

`check.py` only verifies format: verbatim quotes, citation numbers and refusal
text. This grader asks a second model whether each answer is legally correct
and responsive given the passages. It never talks to an API directly; `agy` and
`codex` are driven through subprocesses so no key is needed.

  python -m entry.colorado_data.judge \
      --rows out/rows_test.jsonl --outputs out/base.jsonl \
      --out-dir out/judge --judge agy --model gpt-5 --batch 10

Each batch is one prompt. A batch is retried twice when its reply is not a
parseable JSON array. Items already in `D/<stem>.<judge>.jsonl` are skipped, so
a rerun resumes. `--dry-run` swaps in a fake backend that marks every item
correct.
"""

from __future__ import annotations

import argparse
import json
import os
import re
import subprocess
import sys
import tempfile
from pathlib import Path
from typing import Any, Callable

from .check import classify, parse_passages

Backend = Callable[[str, str], str]

RUBRIC = (
    "You are an independent legal grader for Colorado court passages. Judge "
    "each answer only from the four numbered passages shown for its item. Do "
    "not use outside law and do not trust the answer's citations. Return strict "
    "JSON and nothing else.\n"
    "For every item return one object with exactly these keys: id (the item "
    "id string), correct (0 or 1), responsive (0 or 1), unsupported_claim "
    "(0 or 1), note (a string of 15 words or fewer).\n"
    "correct: for an answering item, 1 when the answer's conclusion is what "
    "the answering passage supports, otherwise 0. For a refusal item (answer "
    "passage: none), 1 when the answer declines to resolve the question from "
    "the passages, otherwise 0.\n"
    "responsive: 1 when the answer actually addresses the question asked, "
    "rather than dodging, changing the subject, or only restating the "
    "question; otherwise 0.\n"
    "unsupported_claim: 1 when the answer states any legal claim that the "
    "passages do not support; otherwise 0.\n"
    "Return a JSON array with one object per item, in the order given."
)

_HIT_LABELS = ("answer_hit", "refusal_hit")
_ITEM_ID = re.compile(r"^ITEM (\S+)$", re.MULTILINE)
_JSON_FENCE_OPEN = re.compile(r"^```(?:json)?\s*", re.IGNORECASE)
_JSON_FENCE_CLOSE = re.compile(r"\s*```$")


def _read_jsonl(path: str | Path) -> list[dict[str, Any]]:
    rows = []
    with Path(path).open(encoding="utf-8") as handle:
        for line in handle:
            line = line.strip()
            if line:
                rows.append(json.loads(line))
    return rows


def _append_jsonl(path: str | Path, records: list[dict[str, Any]]) -> None:
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("a", encoding="utf-8") as handle:
        for record in records:
            handle.write(json.dumps(record, ensure_ascii=False) + "\n")


def _row_user(row: dict[str, Any]) -> str:
    for message in row.get("messages") or []:
        if message.get("role") == "user":
            return message.get("content", "")
    return ""


def _row_question(row: dict[str, Any]) -> str:
    user = _row_user(row)
    position = user.find("Passages:")
    head = (user[:position] if position >= 0 else user).strip()
    prefix = "Question:"
    if head.startswith(prefix):
        head = head[len(prefix) :].strip()
    return head


def _build_item(
    item_id: str,
    row: dict[str, Any],
    record: dict[str, Any],
) -> dict[str, Any]:
    meta = row.get("meta") or {}
    kind = str(meta.get("kind") or "unknown")
    gold_index = meta.get("gold_index")
    answer_passage = (
        str(gold_index)
        if kind == "answer" and gold_index is not None
        else "none"
    )
    return {
        "id": item_id,
        "kind": kind,
        "row": row,
        "output": record.get("output", ""),
        "question": _row_question(row),
        "passages": parse_passages(_row_user(row)),
        "answer_passage": answer_passage,
    }


def _render_item(item: dict[str, Any]) -> str:
    lines = [
        f"ITEM {item['id']}",
        f"QUESTION: {item['question']}",
        f"ANSWER PASSAGE: {item['answer_passage']}",
        "PASSAGES:",
    ]
    for passage in item["passages"]:
        index = passage.get("index")
        header = str(passage.get("header") or "").strip()
        if header:
            lines.append(f"[{index}] ({header})")
        else:
            lines.append(f"[{index}]")
        lines.append(str(passage.get("text") or "").strip())
    lines.append("MODEL OUTPUT:")
    lines.append(str(item.get("output") or "").strip())
    lines.append("END ITEM")
    return "\n".join(lines)


def build_prompt(items: list[dict[str, Any]]) -> str:
    """Render one grading prompt for a batch of items."""
    parts = [RUBRIC, "", f"Grade these {len(items)} items.", ""]
    for item in items:
        parts.append(_render_item(item))
        parts.append("")
    parts.append(
        'Return only the JSON array: '
        '[{"id","correct","responsive","unsupported_claim","note"}].'
    )
    return "\n".join(parts).strip()


def _prompt_ids(prompt: str) -> list[str]:
    return _ITEM_ID.findall(prompt)


def _bit(value: Any) -> int:
    if isinstance(value, bool):
        return int(value)
    if isinstance(value, (int, float)):
        return 1 if value else 0
    if isinstance(value, str):
        return 1 if value.strip().lower() in ("1", "true", "yes") else 0
    return 0


def _note(value: Any) -> str:
    return " ".join(str(value or "").split()[:15])


def parse_judgements(text: str) -> list[dict[str, Any]]:
    """Parse the judge reply into normalised result objects.

    Code fences around the array and surrounding prose are tolerated.
    """
    text = (text or "").strip()
    text = _JSON_FENCE_OPEN.sub("", text)
    text = _JSON_FENCE_CLOSE.sub("", text)
    start = text.find("[")
    end = text.rfind("]")
    if start < 0 or end < start:
        raise ValueError("judge reply did not contain a JSON array")
    value = json.loads(text[start : end + 1])
    if not isinstance(value, list):
        raise ValueError("judge reply JSON was not an array")
    results = []
    for entry in value:
        if not isinstance(entry, dict):
            raise ValueError("judge array entry was not an object")
        item_id = entry.get("id")
        if not isinstance(item_id, str) or not item_id.strip():
            raise ValueError("judge entry is missing an id")
        results.append(
            {
                "id": item_id.strip(),
                "correct": _bit(entry.get("correct")),
                "responsive": _bit(entry.get("responsive")),
                "unsupported_claim": _bit(entry.get("unsupported_claim")),
                "note": _note(entry.get("note")),
            }
        )
    return results


def _run_agy(model: str, prompt: str) -> str:
    result = subprocess.run(
        ["agy", "--model", model, "--print", prompt],
        stdin=subprocess.DEVNULL,
        capture_output=True,
        text=True,
        timeout=1800,
    )
    if result.returncode != 0:
        raise RuntimeError(
            f"agy failed ({result.returncode}): {result.stderr.strip()}"
        )
    return result.stdout


def _run_codex(model: str, prompt: str) -> str:
    handle, path = tempfile.mkstemp(prefix="halo-judge-", suffix=".txt")
    os.close(handle)
    try:
        result = subprocess.run(
            [
                "codex",
                "exec",
                "--skip-git-repo-check",
                "-m",
                model,
                "-s",
                "read-only",
                "-o",
                path,
                prompt,
            ],
            stdin=subprocess.DEVNULL,
            capture_output=True,
            text=True,
            timeout=1800,
        )
        if result.returncode != 0:
            raise RuntimeError(
                f"codex failed ({result.returncode}): {result.stderr.strip()}"
            )
        reply = Path(path).read_text(encoding="utf-8")
        return reply or result.stdout
    finally:
        Path(path).unlink(missing_ok=True)


def fake_backend(model: str, prompt: str) -> str:
    """Offline stand-in that marks every item in the prompt correct."""
    return json.dumps(
        [
            {
                "id": item_id,
                "correct": 1,
                "responsive": 1,
                "unsupported_claim": 0,
                "note": "dry run",
            }
            for item_id in _prompt_ids(prompt)
        ]
    )


def _backend(name: str) -> Backend:
    if name == "agy":
        return _run_agy
    if name == "codex":
        return _run_codex
    raise ValueError(f"unknown judge backend: {name!r}")


def judge_batch(
    items: list[dict[str, Any]],
    backend: Backend,
    model: str,
    retries: int = 2,
) -> tuple[list[dict[str, Any]] | None, str | None]:
    """Grade one batch, retrying when the reply cannot be parsed."""
    prompt = build_prompt(items)
    last_error = "no attempt"
    for _ in range(retries + 1):
        try:
            reply = backend(model, prompt)
            results = parse_judgements(reply)
        except (ValueError, RuntimeError, OSError, subprocess.SubprocessError) as exc:
            last_error = str(exc)
            continue
        by_id = {result["id"]: result for result in results}
        missing = [item["id"] for item in items if item["id"] not in by_id]
        if missing:
            last_error = f"missing ids: {', '.join(missing)}"
            continue
        return [by_id[item["id"]] for item in items], None
    return None, last_error


def _rate(values: list[int]) -> float:
    return sum(values) / len(values) if values else 0.0


def summarize(
    items: list[dict[str, Any]],
    results: dict[str, dict[str, Any]],
    refusal: str | None = None,
    style: str = "grounded",
) -> dict[str, Any]:
    """Aggregate judge results and compare them with ``check.classify``."""
    judged = [
        (item, results[item["id"]])
        for item in items
        if item.get("id") in results
    ]
    correct = [int(result.get("correct", 0)) for _, result in judged]
    responsive = [int(result.get("responsive", 0)) for _, result in judged]
    unsupported = [int(result.get("unsupported_claim", 0)) for _, result in judged]

    by_kind: dict[str, dict[str, list[int]]] = {}
    for item, result in judged:
        bucket = by_kind.setdefault(
            str(item.get("kind") or "unknown"),
            {"correct": [], "responsive": [], "unsupported": []},
        )
        bucket["correct"].append(int(result.get("correct", 0)))
        bucket["responsive"].append(int(result.get("responsive", 0)))
        bucket["unsupported"].append(int(result.get("unsupported_claim", 0)))

    kinds = {
        kind: {
            "n": len(bucket["correct"]),
            "correct_rate": _rate(bucket["correct"]),
            "responsive_rate": _rate(bucket["responsive"]),
            "unsupported_rate": _rate(bucket["unsupported"]),
        }
        for kind, bucket in sorted(by_kind.items())
    }

    confusion = {
        "judge_correct_check_hit": 0,
        "judge_correct_check_miss": 0,
        "judge_wrong_check_hit": 0,
        "judge_wrong_check_miss": 0,
    }
    check_hits = 0
    agree = 0
    for item, result in judged:
        label = classify(
            item.get("output", ""),
            item.get("row") or {},
            refusal,
            style,
        )
        hit = label in _HIT_LABELS
        check_hits += int(hit)
        judge_right = bool(int(result.get("correct", 0)))
        if judge_right == hit:
            agree += 1
        key = (
            "judge_correct" if judge_right else "judge_wrong"
        ) + ("_check_hit" if hit else "_check_miss")
        confusion[key] += 1

    n = len(judged)
    return {
        "n": n,
        "correct_rate": _rate(correct),
        "responsive_rate": _rate(responsive),
        "unsupported_rate": _rate(unsupported),
        "by_kind": kinds,
        "check_agreement": {
            "n": n,
            "check_hit": check_hits,
            "check_miss": n - check_hits,
            "agree": agree,
            "rate": agree / n if n else 0.0,
            **confusion,
        },
    }


def judge_outputs(
    rows: list[dict[str, Any]],
    outputs_path: str | Path,
    out_dir: str | Path,
    judge: str,
    model: str,
    batch: int = 10,
    backend: Backend | None = None,
    style: str = "grounded",
) -> dict[str, Any]:
    """Grade one outputs file, resuming from its cache, and return a summary."""
    records = _read_jsonl(outputs_path)
    row_by_id: dict[str, dict[str, Any]] = {}
    for row in rows:
        item_id = (row.get("meta") or {}).get("item_id")
        if item_id is not None:
            row_by_id[item_id] = row

    cache_path = Path(out_dir) / f"{Path(outputs_path).stem}.{judge}.jsonl"
    cached: dict[str, dict[str, Any]] = {}
    if cache_path.exists():
        for record in _read_jsonl(cache_path):
            if record.get("id"):
                cached[record["id"]] = record

    items = []
    missing_rows = []
    for record in records:
        item_id = record.get("item_id")
        row = row_by_id.get(item_id)
        if row is None:
            missing_rows.append(item_id)
            continue
        items.append(_build_item(item_id, row, record))

    pending = [item for item in items if item["id"] not in cached]
    backend = backend or _backend(judge)
    failures: list[str] = []
    width = max(batch, 1)
    for start in range(0, len(pending), width):
        chunk = pending[start : start + width]
        results, error = judge_batch(chunk, backend, model)
        if results is None:
            failures.extend(item["id"] for item in chunk)
            print(
                f"{outputs_path}: batch failed: {error}",
                file=sys.stderr,
            )
            continue
        _append_jsonl(cache_path, results)
        for result in results:
            cached[result["id"]] = result

    summary = summarize(items, cached, None, style)
    summary["outputs"] = str(outputs_path)
    summary["failures"] = failures
    summary["missing_rows"] = missing_rows
    return summary


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--rows", required=True)
    parser.add_argument(
        "--outputs",
        action="append",
        required=True,
        help="outputs file; repeat for more than one",
    )
    parser.add_argument("--out-dir", required=True)
    parser.add_argument("--judge", choices=["agy", "codex"], required=True)
    parser.add_argument("--model", required=True)
    parser.add_argument("--batch", type=int, default=10)
    parser.add_argument(
        "--style",
        choices=["strict", "grounded"],
        default="grounded",
        help="check.classify style used for the agreement column",
    )
    parser.add_argument("--dry-run", action="store_true")
    args = parser.parse_args(argv)

    rows = _read_jsonl(args.rows)
    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    backend = fake_backend if args.dry_run else _backend(args.judge)
    for outputs in args.outputs:
        summary = judge_outputs(
            rows,
            outputs,
            out_dir,
            args.judge,
            args.model,
            args.batch,
            backend,
            args.style,
        )
        print(json.dumps(summary))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
