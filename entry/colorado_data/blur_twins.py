"""Build key-fact-blurred refusal twins from quote-and-cite answer rows."""

from __future__ import annotations

import argparse
import hashlib
import json
import os
import random
import re
from collections import deque
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from typing import Any

import requests

from .check import (
    MIN_QUOTE_WORDS,
    check_row,
    normalize,
    parse_passages,
    quoted_spans,
    split_sentences,
)
from .items import (
    REFUSAL,
    OpenAICompatClient,
    _call_client,
    _read_jsonl,
    _write_jsonl,
)

VARIANT = "cf_blur"
TEACHER_SYSTEM = "You minimally edit one legal passage. Return only strict JSON."
REPLACEMENT = "the period provided by law"

_CITE_RE = re.compile(r"\[(\d+)\]")
_DIGIT_RE = re.compile(r"\d+")
_WORD_RE = re.compile(r"[a-z0-9]+")

_ONES = (
    "one",
    "two",
    "three",
    "four",
    "five",
    "six",
    "seven",
    "eight",
    "nine",
)
_TEENS = (
    "ten",
    "eleven",
    "twelve",
    "thirteen",
    "fourteen",
    "fifteen",
    "sixteen",
    "seventeen",
    "eighteen",
    "nineteen",
)
_TENS = ("twenty", "thirty")
_COMPOUND = tuple(f"{tens}[- ]{ones}" for tens in _TENS for ones in _ONES)
_NUMBER_WORDS = _COMPOUND + _TENS + _TEENS + _ONES + ("hundred", "thousand")
_NUMBER_WORD_RE = re.compile(
    r"\b(?:" + "|".join(re.escape(word) for word in _NUMBER_WORDS) + r")\b",
    re.IGNORECASE,
)


def _content(row: dict[str, Any], role: str) -> str:
    for message in row.get("messages") or []:
        if message.get("role") == role:
            return str(message.get("content") or "")
    return ""


def _question_of(user_text: str) -> str:
    position = user_text.find("\n\nPassages:")
    if position < 0:
        position = user_text.find("Passages:")
    head = user_text[:position].strip() if position >= 0 else user_text.strip()
    if head.lower().startswith("question:"):
        head = head[len("question:") :].strip()
    return head


def _all_spans(answer: str) -> list[str]:
    return [span for span in quoted_spans(answer) if normalize(span)]


def _gold_spans(answer: str, gold_index: int) -> list[str]:
    spans: list[str] = []
    for sentence in split_sentences(answer):
        cited = {int(match.group(1)) for match in _CITE_RE.finditer(sentence)}
        if gold_index not in cited:
            continue
        for span in quoted_spans(sentence):
            if len(normalize(span).split()) >= MIN_QUOTE_WORDS:
                spans.append(span)
    return spans


def _blur_span(text: str) -> str:
    text = _DIGIT_RE.sub(REPLACEMENT, text)
    return _NUMBER_WORD_RE.sub(REPLACEMENT, text)


def dry_run_blur(passage: str, spans: list[str]) -> str:
    """Offline stand-in that blurs every number inside each quoted span."""
    blurred = passage
    for span in spans:
        if not span:
            continue
        replacement = _blur_span(span)
        if replacement == span:
            continue
        if span in blurred:
            blurred = blurred.replace(span, replacement)
        else:
            pattern = re.compile(
                r"\s+".join(re.escape(part) for part in span.split())
            )
            blurred = pattern.sub(replacement, blurred)
    return blurred


def _teacher_messages(
    question: str,
    gold_text: str,
    spans: list[str],
) -> list[dict[str, str]]:
    quoted = "\n".join(f'- "{span}"' for span in spans) or "- (none)"
    user = (
        f"Question: {question}\n\n"
        f"Passage:\n{gold_text}\n\n"
        "The answer quotes these spans from the passage:\n"
        f"{quoted}\n\n"
        "Rewrite the passage so it no longer states the specific fact that "
        "answers the question (the number, deadline, amount, standard, party, "
        "or holding the quotes rely on). Replace only that fact with vague "
        "wording such as 'within the time provided by law', 'an amount set by "
        "statute', 'as the court deems appropriate', 'in accordance with "
        "applicable rules'. Keep every other word identical, stay on the same "
        "topic, and do not add any new fact, case, statute or number. "
        'Return {"passage": "..."}.'
    )
    return [
        {"role": "system", "content": TEACHER_SYSTEM},
        {"role": "user", "content": user},
    ]


def _parse_passage_object(text: str) -> str:
    text = str(text or "").strip()
    text = re.sub(r"^```(?:json)?\s*", "", text, flags=re.IGNORECASE)
    text = re.sub(r"\s*```$", "", text)
    start = text.find("{")
    end = text.rfind("}")
    if start < 0 or end < start:
        raise ValueError("teacher response did not contain a JSON object")
    value = json.loads(text[start : end + 1])
    if not isinstance(value, dict):
        raise ValueError("teacher response JSON was not an object")
    passage = value.get("passage")
    if not isinstance(passage, str) or not passage.strip():
        raise ValueError("teacher response is missing a passage")
    return passage.strip()


def _word_set(text: str) -> set[str]:
    return set(_WORD_RE.findall(normalize(text).lower()))


def _reject_reason(
    original: str,
    new: str,
    gold_spans: list[str],
) -> str | None:
    original_norm = normalize(original)
    new_norm = normalize(new)
    if not new_norm:
        return "empty"
    if new_norm == original_norm:
        return "unchanged"
    for span in gold_spans:
        span_norm = normalize(span)
        if span_norm and span_norm in new_norm:
            return "quote_kept"
    original_words = len(original_norm.split())
    new_words = len(new_norm.split())
    if not original_words:
        return "length"
    ratio = new_words / original_words
    if ratio < 0.6 or ratio > 1.4:
        return "length"
    original_set = _word_set(original)
    new_set = _word_set(new)
    union = original_set | new_set
    if union and len(original_set & new_set) / len(union) < 0.6:
        return "overlap"
    if set(_DIGIT_RE.findall(new)) - set(_DIGIT_RE.findall(original)):
        return "new_number"
    return None


def _replace_passage_text(
    user_text: str,
    gold_index: int,
    old_text: str,
    new_text: str,
) -> str | None:
    marker = user_text.find("Passages:")
    if marker < 0:
        return None
    header = user_text.find(f"[{gold_index}] (", marker)
    if header < 0:
        return None
    start = user_text.find(old_text, header)
    if start < 0:
        return None
    return user_text[:start] + new_text + user_text[start + len(old_text) :]


def _make_twin(row: dict[str, Any], new_user: str) -> dict[str, Any]:
    meta = dict(row.get("meta") or {})
    parent_id = str(meta.get("item_id") or "")
    meta.update(
        {
            "item_id": f"{parent_id}-{VARIANT}",
            "parent_id": parent_id,
            "kind": "refusal",
            "variant": VARIANT,
        }
    )
    return {
        "messages": [
            {"role": "system", "content": _content(row, "system")},
            {"role": "user", "content": new_user},
            {"role": "assistant", "content": REFUSAL},
        ],
        "meta": meta,
    }


def _process_row(
    row: dict[str, Any],
    client: Any = None,
    dry_run: bool = False,
) -> tuple[dict[str, Any] | None, str | None]:
    meta = row.get("meta") or {}
    gold_index = meta.get("gold_index")
    user_text = _content(row, "user")
    answer = _content(row, "assistant")
    if not isinstance(gold_index, int):
        return None, "invalid_row"
    passages = parse_passages(user_text)
    if not (1 <= gold_index <= len(passages)):
        return None, "invalid_row"
    gold_text = str(passages[gold_index - 1].get("text") or "")
    if not gold_text:
        return None, "invalid_row"

    spans = _all_spans(answer)
    gold_spans = _gold_spans(answer, gold_index)
    try:
        if dry_run:
            new_text = dry_run_blur(gold_text, spans)
        else:
            raw = _call_client(
                client,
                _teacher_messages(_question_of(user_text), gold_text, spans),
            )
            new_text = _parse_passage_object(raw)
    except (requests.RequestException, ValueError, KeyError, TypeError):
        return None, "teacher_error"

    reason = _reject_reason(gold_text, new_text, gold_spans)
    if reason is not None:
        return None, reason

    new_user = _replace_passage_text(
        user_text, gold_index, gold_text, new_text
    )
    if new_user is None:
        return None, "passage_not_found"

    twin = _make_twin(row, new_user)
    if check_row(twin, None, "grounded").get("verdict") != "PASS":
        return None, "check_fail"
    return twin, None


def build_twins(
    rows: list[dict[str, Any]],
    n: int = 300,
    seed: int = 42,
    workers: int = 8,
    client: Any = None,
    dry_run: bool = False,
) -> tuple[list[dict[str, Any]], dict[str, Any]]:
    """Return accepted twins in shuffled order and a summary."""
    candidates = [
        row
        for row in rows
        if (row.get("meta") or {}).get("kind") == "answer"
        and (row.get("meta") or {}).get("variant") is None
    ]
    order = list(range(len(candidates)))
    random.Random(seed).shuffle(order)
    ordered = [candidates[index] for index in order]

    if not dry_run and client is None and candidates:
        client = OpenAICompatClient()

    accepted: list[tuple[int, dict[str, Any]]] = []
    rejected: dict[str, int] = {}
    tried = 0
    worker_count = max(1, int(workers))

    with ThreadPoolExecutor(max_workers=worker_count) as executor:
        pending: deque[tuple[int, Any]] = deque()
        next_index = 0
        try:
            while len(accepted) < n and (
                pending or next_index < len(ordered)
            ):
                while (
                    next_index < len(ordered)
                    and len(pending) < worker_count
                ):
                    pending.append(
                        (
                            next_index,
                            executor.submit(
                                _process_row,
                                ordered[next_index],
                                client,
                                dry_run,
                            ),
                        )
                    )
                    next_index += 1
                index, future = pending.popleft()
                tried += 1
                twin, reason = future.result()
                if twin is None:
                    rejected[reason] = rejected.get(reason, 0) + 1
                else:
                    accepted.append((index, twin))
        finally:
            for _, future in pending:
                future.cancel()

    accepted.sort(key=lambda pair: pair[0])
    twins = [twin for _, twin in accepted[:n]]
    summary = {
        "accepted": len(twins),
        "rejected": dict(sorted(rejected.items())),
        "tried": tried,
    }
    return twins, summary


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--rows", required=True)
    parser.add_argument("--out", required=True)
    parser.add_argument("--n", type=int, default=300)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--workers", type=int, default=8)
    parser.add_argument("--dry-run", action="store_true")
    args = parser.parse_args(argv)

    rows = _read_jsonl(args.rows)
    twins, summary = build_twins(
        rows,
        n=args.n,
        seed=args.seed,
        workers=args.workers,
        dry_run=args.dry_run,
    )
    _write_jsonl(args.out, twins)

    manifest = {
        "input_sha256": hashlib.sha256(
            Path(args.rows).read_bytes()
        ).hexdigest(),
        "seed": args.seed,
        "n": args.n,
        "model": os.environ.get("GEN_MODEL", ""),
        "summary": summary,
    }
    Path(str(args.out) + ".manifest.json").write_text(
        json.dumps(manifest, indent=2) + "\n", encoding="utf-8"
    )
    print(json.dumps(summary))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
