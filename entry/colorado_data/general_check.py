"""Everyday-chat regression check: build plain chat rows and score answers.

Prompts carry one of five kinds. Factual, arithmetic and constraint items carry
an ``expect`` and are checked automatically; writing and summarize items have no
single right answer and are listed with the first 200 characters of each output
for a person or a judge model to read.

Usage (from the repo root):
  python entry/colorado_data/general_check.py make-rows --out rows.jsonl
  python entry/colorado_data/general_check.py score --prompts general_prompts.jsonl \
      --outputs base.jsonl --outputs trained.jsonl

``make-rows`` writes the {"messages": [system, user], "meta": {"item_id"}} rows
entry/modal/eval_modal.py reads. ``score`` reads eval_modal's {"item_id",
"output"} files and prints per-kind pass rates side by side as JSON.

``--prompts`` takes either the prompt file or the rows ``make-rows`` wrote.
"""

from __future__ import annotations

import argparse
import json
import re
from pathlib import Path
from typing import Any, Iterable

SYSTEM_PROMPT = "You are a helpful assistant."
DEFAULT_PROMPTS = Path(__file__).with_name("general_prompts.jsonl")
AUTO_KINDS = ("factual", "arithmetic", "constraint")
MANUAL_KINDS = ("writing", "summarize")
EXCERPT_CHARS = 200

_NUMBER = re.compile(r"-?\d[\d,]*(?:\.\d+)?")
_WORD = re.compile(r"[A-Za-z0-9']+")
_BULLET = re.compile(r"^(?:[-*\u2022]|\d+[.)])\s+")
_SENTENCE_END = re.compile(r"[.!?]+(?=\s|$)")
_CURLY = str.maketrans(
    {
        "\u2018": "'",
        "\u2019": "'",
        "\u201c": '"',
        "\u201d": '"',
    }
)


def read_jsonl(path: str | Path) -> list[dict[str, Any]]:
    rows = []
    with Path(path).open(encoding="utf-8") as handle:
        for line in handle:
            line = line.strip()
            if line:
                rows.append(json.loads(line))
    return rows


def write_jsonl(path: str | Path, rows: Iterable[dict[str, Any]]) -> None:
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8") as handle:
        for row in rows:
            handle.write(json.dumps(row, ensure_ascii=False) + "\n")


def normalize(text: str) -> str:
    """Lowercase, straighten curly quotes and collapse whitespace."""
    text = (text or "").translate(_CURLY).lower()
    return " ".join(text.split())


def _tokens(text: str) -> list[str]:
    return _WORD.findall(normalize(text))


def _numbers(text: str) -> list[float]:
    values = []
    for match in _NUMBER.finditer(text or ""):
        try:
            values.append(float(match.group(0).replace(",", "")))
        except ValueError:
            pass
    return values


def _as_number(value: Any) -> float | None:
    try:
        return float(str(value).replace(",", "").strip())
    except ValueError:
        return None


def score_factual(output: str, expect: str) -> bool:
    """Pass when every word of the expected answer appears in the output."""
    wanted = _tokens(str(expect))
    found = set(_tokens(output))
    return bool(wanted) and all(token in found for token in wanted)


def score_arithmetic(output: str, expect: str) -> bool:
    """Pass when any number in the output equals the expected number."""
    target = _as_number(expect)
    if target is None:
        return False
    return any(abs(value - target) < 1e-6 for value in _numbers(output))


def _nonempty_lines(text: str) -> list[str]:
    return [line.strip() for line in (text or "").splitlines() if line.strip()]


def _sentence_count(text: str) -> int:
    stripped = (text or "").strip()
    if not stripped:
        return 0
    return len(_SENTENCE_END.findall(stripped)) or 1


def _first_line(text: str) -> str:
    lines = _nonempty_lines(text)
    return lines[0] if lines else ""


def check_all_lowercase(output: str) -> bool:
    letters = [char for char in output if char.isalpha()]
    return bool(letters) and not any(char.isupper() for char in letters)


def check_exactly_3_bullets(output: str) -> bool:
    bullets = [line for line in _nonempty_lines(output) if _BULLET.match(line)]
    return len(bullets) == 3


def check_two_word_title(output: str) -> bool:
    line = _first_line(output)
    line = re.sub(r"^title\s*[:\-]\s*", "", line, flags=re.IGNORECASE)
    line = line.strip().strip("\"'").strip()
    return len(_WORD.findall(line)) == 2


def check_max_10_words(output: str) -> bool:
    words = _WORD.findall(output or "")
    return 0 < len(words) <= 10


def check_starts_with_because(output: str) -> bool:
    return (output or "").strip().lower().startswith("because")


def check_no_commas(output: str) -> bool:
    return bool((output or "").strip()) and "," not in output


def check_exactly_one_sentence(output: str) -> bool:
    return _sentence_count(output) == 1


def check_ends_with_question_mark(output: str) -> bool:
    return (output or "").strip().endswith("?")


def check_contains_exactly_one_banana(output: str) -> bool:
    return len(re.findall(r"\bbanana\b", (output or "").lower())) == 1


def check_uppercase_only(output: str) -> bool:
    letters = [char for char in output if char.isalpha()]
    return bool(letters) and not any(char.islower() for char in letters)


CONSTRAINT_SCORERS = {
    "all_lowercase": check_all_lowercase,
    "exactly_3_bullets": check_exactly_3_bullets,
    "two_word_title": check_two_word_title,
    "max_10_words": check_max_10_words,
    "starts_with_because": check_starts_with_because,
    "no_commas": check_no_commas,
    "exactly_one_sentence": check_exactly_one_sentence,
    "ends_with_question_mark": check_ends_with_question_mark,
    "contains_exactly_one_banana": check_contains_exactly_one_banana,
    "uppercase_only": check_uppercase_only,
}


def score_constraint(output: str, constraint: str) -> bool:
    scorer = CONSTRAINT_SCORERS.get(constraint)
    if scorer is None:
        raise ValueError(f"unknown constraint: {constraint!r}")
    return scorer(output)


def score_item(item: dict[str, Any], output: str) -> bool | None:
    """True/False for an automatic item; None when a person has to read it."""
    kind = item.get("kind")
    expect = item.get("expect")
    if kind == "factual" and expect is not None:
        return score_factual(output, str(expect))
    if kind == "arithmetic" and expect is not None:
        return score_arithmetic(output, str(expect))
    if kind == "constraint" and expect is not None:
        return score_constraint(output, str(expect))
    return None


def build_rows(items: Iterable[dict[str, Any]]) -> list[dict[str, Any]]:
    rows = []
    for item in items:
        meta: dict[str, Any] = {"item_id": item["id"], "kind": item["kind"]}
        if "expect" in item:
            meta["expect"] = item["expect"]
        rows.append(
            {
                "messages": [
                    {"role": "system", "content": SYSTEM_PROMPT},
                    {"role": "user", "content": item["prompt"]},
                ],
                "meta": meta,
            }
        )
    return rows


def load_prompts(path: str | Path) -> list[dict[str, Any]]:
    """Read a prompt file, or rows ``make-rows`` wrote, back to prompt items."""
    items = []
    for row in read_jsonl(path):
        if "messages" in row:
            meta = row.get("meta") or {}
            user = next(
                (
                    message.get("content", "")
                    for message in row["messages"]
                    if message.get("role") == "user"
                ),
                "",
            )
            item: dict[str, Any] = {
                "id": meta.get("item_id"),
                "prompt": user,
                "kind": meta.get("kind"),
            }
            if "expect" in meta:
                item["expect"] = meta["expect"]
        else:
            item = dict(row)
        items.append(item)
    return items


def summarize(
    items: Iterable[dict[str, Any]], outputs: dict[str, str]
) -> dict[str, dict[str, Any]]:
    """Per-kind n / pass / rate, or n / manual for the kinds a person reads."""
    counts: dict[str, dict[str, int]] = {}
    for item in items:
        kind = str(item.get("kind"))
        bucket = counts.setdefault(kind, {"n": 0, "pass": 0})
        bucket["n"] += 1
        if score_item(item, outputs.get(item.get("id"), "")) is True:
            bucket["pass"] += 1

    summary: dict[str, dict[str, Any]] = {}
    for kind, bucket in counts.items():
        if kind in AUTO_KINDS:
            n = bucket["n"]
            summary[kind] = {
                "n": n,
                "pass": bucket["pass"],
                "rate": bucket["pass"] / n if n else 0.0,
            }
        else:
            summary[kind] = {"n": bucket["n"], "manual": True}
    return summary


def _excerpt(output: str) -> str:
    return (output or "").strip()[:EXCERPT_CHARS]


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    subparsers = parser.add_subparsers(dest="command", required=True)

    make_rows = subparsers.add_parser(
        "make-rows", help="write eval_modal's messages/meta rows"
    )
    make_rows.add_argument("--out", required=True, help="rows.jsonl path")
    make_rows.add_argument(
        "--prompts", default=str(DEFAULT_PROMPTS), help="prompt file (default: bundled)"
    )

    score = subparsers.add_parser(
        "score", help="score eval outputs and print per-kind pass rates as JSON"
    )
    score.add_argument("--prompts", required=True, help="prompt file or make-rows output")
    score.add_argument(
        "--outputs",
        action="append",
        required=True,
        help="eval_modal outputs file; pass once per side",
    )

    args = parser.parse_args(argv)

    if args.command == "make-rows":
        items = load_prompts(args.prompts)
        write_jsonl(args.out, build_rows(items))
        print(f"wrote {len(items)} rows to {args.out}")
        return 0

    items = load_prompts(args.prompts)
    loaded = {
        Path(path).name: {
            record.get("item_id"): record.get("output", "")
            for record in read_jsonl(path)
        }
        for path in args.outputs
    }

    files = {
        label: summarize(items, outputs) for label, outputs in loaded.items()
    }

    manual_review = []
    for item in items:
        if item.get("kind") not in MANUAL_KINDS:
            continue
        manual_review.append(
            {
                "item_id": item.get("id"),
                "kind": item.get("kind"),
                "prompt": item.get("prompt"),
                "outputs": {
                    label: _excerpt(outputs.get(item.get("id"), ""))
                    for label, outputs in loaded.items()
                },
            }
        )

    print(
        json.dumps(
            {"files": files, "manual_review": manual_review},
            indent=2,
            ensure_ascii=False,
        )
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
