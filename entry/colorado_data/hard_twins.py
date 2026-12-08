"""Build harder held-out refusal twins from existing grounded test rows."""

from __future__ import annotations

import argparse
import copy
import difflib
import json
import random
import re
from typing import Any

import requests

from .check import normalize, parse_passages, quoted_spans
from .items import (
    OpenAICompatClient,
    REFUSAL,
    _call_client,
    _read_jsonl,
    _write_jsonl,
    render_user,
)

MAX_EDIT_SHARE = 0.30
MAX_NEIGHBOURS = 3
VARIANTS = ("same_case", "minimal_edit_remove", "minimal_edit_flip")

_NUMBER = re.compile(r"\b\d+(?:\.\d+)?\b")
_YES_NO_FALLBACKS = (
    ("may not", "may"),
    ("must not", "may"),
    ("must", "need not"),
    ("shall", "need not"),
    ("may", "may not"),
)


def _index_passages(
    passages: list[dict[str, Any]],
) -> tuple[
    dict[str, dict[str, Any]],
    dict[tuple[str, str], dict[str, Any]],
    dict[str, list[dict[str, Any]]],
]:
    """Index the passage file by text, by (text, header) and by case."""
    by_text: dict[str, dict[str, Any]] = {}
    by_header: dict[tuple[str, str], dict[str, Any]] = {}
    by_case: dict[str, list[dict[str, Any]]] = {}
    for passage in passages:
        text_key = normalize(str(passage.get("text") or ""))
        by_text.setdefault(text_key, passage)
        header = (
            f"{passage.get('case_title') or passage.get('title') or 'Unknown case'}, "
            f"{passage.get('date') or 'n.d.'}"
        )
        by_header[(text_key, normalize(header))] = passage
        case_id = passage.get("case_id")
        if case_id:
            by_case.setdefault(case_id, []).append(passage)
    return by_text, by_header, by_case


def _question_of(row: dict[str, Any]) -> str:
    user = _user_of(row)
    marker = "\n\nPassages:"
    position = user.find(marker)
    if position < 0:
        position = user.find("Passages:")
    head = user[:position].strip() if position >= 0 else user.strip()
    if head.lower().startswith("question:"):
        head = head[len("question:") :].strip()
    return head or str((row.get("meta") or {}).get("question") or "").strip()


def _user_of(row: dict[str, Any]) -> str:
    return next(
        (
            str(message.get("content") or "")
            for message in row.get("messages") or []
            if message.get("role") == "user"
        ),
        "",
    )


def _system_of(row: dict[str, Any]) -> str:
    return next(
        (
            str(message.get("content") or "")
            for message in row.get("messages") or []
            if message.get("role") == "system"
        ),
        "",
    )


def _assistant_of(row: dict[str, Any]) -> str:
    return next(
        (
            str(message.get("content") or "")
            for message in row.get("messages") or []
            if message.get("role") == "assistant"
        ),
        "",
    )


def _row_records(
    row: dict[str, Any],
    by_text: dict[str, dict[str, Any]],
    by_header: dict[tuple[str, str], dict[str, Any]],
) -> list[dict[str, Any]] | None:
    """Map the numbered passages in a row back to the passage file."""
    records = []
    for parsed in parse_passages(_user_of(row)):
        text_key = normalize(parsed.get("text") or "")
        record = by_header.get((text_key, normalize(parsed.get("header") or "")))
        if record is None:
            record = by_text.get(text_key)
        if record is None:
            return None
        records.append(record)
    return records


def _parse_json_object(text: str) -> dict[str, Any]:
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
    return value


def _string_field(obj: dict[str, Any], name: str) -> str | None:
    value = obj.get(name)
    if not isinstance(value, str) or not value.strip():
        return None
    return value.strip()


def _word_change_share(before: str, after: str) -> float:
    """Share of words that differ between two texts."""
    old = normalize(before).lower().split()
    new = normalize(after).lower().split()
    denominator = max(len(old), len(new))
    if not denominator:
        return 1.0
    matcher = difflib.SequenceMatcher(a=old, b=new, autojunk=False)
    changed = sum(
        max(old_end - old_start, new_end - new_start)
        for tag, old_start, old_end, new_start, new_end in matcher.get_opcodes()
        if tag != "equal"
    )
    return changed / denominator


def _answerable_messages(
    question: str,
    passages: list[dict[str, Any]],
) -> list[dict[str, str]]:
    system = (
        "You decide whether any numbered passage answers a question. "
        "Return only strict JSON."
    )
    user = (
        render_user(question, passages)
        + "\n\nDecide whether ANY of the passages states the fact the question "
        "asks for. A passage answers only if it states that fact; a passage on "
        "the same topic does not answer it.\n"
        'Return strict JSON with exactly one boolean field: '
        '{"answers": true} if a passage answers the question, or '
        '{"answers": false} if none does.'
    )
    return [
        {"role": "system", "content": system},
        {"role": "user", "content": user},
    ]


def _remove_messages(
    question: str,
    gold: dict[str, Any],
    spans: list[str],
) -> list[dict[str, str]]:
    system = (
        "You edit one legal passage to remove a fact. Return only strict JSON."
    )
    quoted = "\n".join(f'- "{span}"' for span in spans)
    user = (
        f"Question: {question}\n\n"
        f"Passage:\n{str(gold.get('text') or '').strip()}\n\n"
        "The answer quotes these spans from the passage:\n"
        f"{quoted}\n\n"
        "Edit the passage so it no longer states the fact those quotes state. "
        "Delete or neutralize one clause. Keep the length and style.\n"
        'Return strict JSON with exactly one string field: {"edited": "..."}.'
    )
    return [
        {"role": "system", "content": system},
        {"role": "user", "content": user},
    ]


def _flip_messages(
    question: str,
    gold: dict[str, Any],
) -> list[dict[str, str]]:
    system = (
        "You edit one legal passage to change one fact. Return only strict JSON."
    )
    user = (
        f"Question: {question}\n\n"
        f"Passage:\n{str(gold.get('text') or '').strip()}\n\n"
        "Change exactly ONE dispositive number, date, or yes/no outcome in the "
        "passage. Keep the rest of the passage the same.\n"
        'Return strict JSON with exactly three string fields: '
        '{"edited": "...", "changed_from": "...", "changed_to": "..."}. '
        "changed_to must appear in edited and changed_from must not."
    )
    return [
        {"role": "system", "content": system},
        {"role": "user", "content": user},
    ]


def dry_run_answers_question(
    question: str,
    passages: list[dict[str, Any]],
) -> bool:
    """Offline stand-in: a candidate twin never answers the question."""
    return False


def dry_run_remove(gold_text: str, answer: str) -> dict[str, str]:
    """Offline stand-in: replace each quoted span with neutral wording."""
    edited = gold_text
    spans = sorted(
        (span for span in quoted_spans(answer) if normalize(span)),
        key=len,
        reverse=True,
    )
    for span in spans:
        if span in edited:
            edited = edited.replace(span, "this detail")
    edited = " ".join(edited.split())
    if edited == " ".join(gold_text.split()):
        raise ValueError("dry run could not find a quoted span in the passage")
    return {"edited": edited}


def dry_run_flip(gold_text: str) -> dict[str, str]:
    """Offline stand-in: change the first number, or a yes/no word."""
    match = _NUMBER.search(gold_text)
    if match:
        value = match.group(0)
        replacement = str(int(value) + 1) if value.isdigit() else f"{value}1"
        pattern = re.compile(rf"(?<!\d){re.escape(value)}(?!\d)")
        edited = pattern.sub(replacement, gold_text)
        return {
            "edited": " ".join(edited.split()),
            "changed_from": value,
            "changed_to": replacement,
        }
    for old, new in _YES_NO_FALLBACKS:
        pattern = re.compile(rf"\b{re.escape(old)}\b")
        if pattern.search(gold_text):
            edited = pattern.sub(new, gold_text)
            return {
                "edited": " ".join(edited.split()),
                "changed_from": old,
                "changed_to": new,
            }
    raise ValueError("dry run found no number or yes/no outcome to flip")


def _ask_answers_question(
    question: str,
    passages: list[dict[str, Any]],
    client: Any,
    dry_run: bool,
) -> bool:
    if dry_run:
        return dry_run_answers_question(question, passages)
    raw = _call_client(client, _answerable_messages(question, passages))
    value = _parse_json_object(raw).get("answers")
    if isinstance(value, bool):
        return value
    if isinstance(value, str):
        word = value.strip().lower()
        if word in {"yes", "true", "1", "y"}:
            return True
        if word in {"no", "false", "0", "n"}:
            return False
    raise ValueError("teacher response is missing a boolean answers field")


def _remove_ok(
    original: str,
    edited: str,
    spans: list[str],
) -> tuple[bool, str | None]:
    if not normalize(edited):
        return False, "empty_edit"
    edited_norm = normalize(edited).lower()
    for span in spans:
        span_norm = normalize(span).lower()
        if span_norm and span_norm in edited_norm:
            return False, "quote_kept"
    if _word_change_share(original, edited) >= MAX_EDIT_SHARE:
        return False, "edited_too_much"
    return True, None


def _flip_ok(
    edited: str,
    changed_from: str,
    changed_to: str,
) -> tuple[bool, str | None]:
    edited_norm = normalize(edited).lower()
    from_norm = normalize(changed_from).lower()
    to_norm = normalize(changed_to).lower()
    if not from_norm or not to_norm:
        return False, "empty_change"
    if to_norm not in edited_norm:
        return False, "changed_to_missing"
    if from_norm in edited_norm:
        return False, "changed_from_present"
    return True, None


def _same_case_candidates(
    gold: dict[str, Any],
    records: list[dict[str, Any]],
    by_case: dict[str, list[dict[str, Any]]],
    rng: random.Random,
) -> list[dict[str, Any]]:
    case_id = gold.get("case_id")
    case_rows = by_case.get(case_id, [])
    gold_id = gold.get("passage_id")
    gold_pos = next(
        (
            index
            for index, passage in enumerate(case_rows)
            if passage.get("passage_id") == gold_id
        ),
        None,
    )
    if gold_pos is None:
        return []
    present = {passage.get("passage_id") for passage in records}
    order = list(range(len(case_rows)))
    rng.shuffle(order)
    candidates = []
    for index in order:
        passage = case_rows[index]
        if passage.get("passage_id") == gold_id:
            continue
        if passage.get("passage_id") in present:
            continue
        if str(passage.get("section", "majority")).lower() != "majority":
            continue
        candidates.append((abs(index - gold_pos), passage))
    candidates.sort(key=lambda pair: pair[0])
    return [passage for _, passage in candidates]


def _make_row(
    parent: dict[str, Any],
    question: str,
    passages: list[dict[str, Any]],
    answer: str,
    variant: str,
    kind: str,
) -> dict[str, Any]:
    parent_meta = dict(parent.get("meta") or {})
    parent_id = str(parent_meta.get("item_id") or "")
    meta = dict(parent_meta)
    meta.update(
        {
            "item_id": f"{parent_id}-{variant}" if parent_id else variant,
            "parent_id": parent_id,
            "variant": variant,
            "kind": kind,
        }
    )
    return {
        "messages": [
            {"role": "system", "content": _system_of(parent)},
            {"role": "user", "content": render_user(question, passages)},
            {"role": "assistant", "content": answer},
        ],
        "meta": meta,
    }


def _same_case(
    row: dict[str, Any],
    question: str,
    records: list[dict[str, Any]],
    by_case: dict[str, list[dict[str, Any]]],
    gold_index: int,
    client: Any,
    dry_run: bool,
    rng: random.Random,
) -> tuple[dict[str, Any] | None, str | None]:
    slot = gold_index - 1
    gold = records[slot]
    candidates = _same_case_candidates(gold, records, by_case, rng)
    if not candidates:
        return None, "no_candidate"
    for candidate in candidates[:MAX_NEIGHBOURS]:
        trial = list(records)
        trial[slot] = copy.deepcopy(candidate)
        try:
            answers = _ask_answers_question(question, trial, client, dry_run)
        except (requests.RequestException, ValueError, KeyError, TypeError):
            return None, "teacher_error"
        if not answers:
            return (
                _make_row(row, question, trial, REFUSAL, "same_case", "refusal"),
                None,
            )
    return None, "all_answerable"


def _minimal_edit_remove(
    row: dict[str, Any],
    question: str,
    records: list[dict[str, Any]],
    gold_index: int,
    client: Any,
    dry_run: bool,
) -> tuple[dict[str, Any] | None, str | None]:
    slot = gold_index - 1
    gold = records[slot]
    gold_text = str(gold.get("text") or "")
    spans = [span for span in quoted_spans(_assistant_of(row)) if normalize(span)]
    if not spans:
        return None, "no_quotes"
    try:
        if dry_run:
            reply = dry_run_remove(gold_text, _assistant_of(row))
        else:
            raw = _call_client(client, _remove_messages(question, gold, spans))
            reply = _parse_json_object(raw)
    except (requests.RequestException, ValueError, KeyError, TypeError):
        return None, "teacher_error"
    edited = _string_field(reply, "edited")
    if edited is None:
        return None, "bad_reply"
    ok, reason = _remove_ok(gold_text, edited, spans)
    if not ok:
        return None, reason
    trial = list(records)
    trial[slot] = dict(gold, text=edited)
    return (
        _make_row(
            row, question, trial, REFUSAL, "minimal_edit_remove", "refusal"
        ),
        None,
    )


def _minimal_edit_flip(
    row: dict[str, Any],
    question: str,
    records: list[dict[str, Any]],
    gold_index: int,
    client: Any,
    dry_run: bool,
) -> tuple[dict[str, Any] | None, str | None]:
    slot = gold_index - 1
    gold = records[slot]
    gold_text = str(gold.get("text") or "")
    try:
        if dry_run:
            reply = dry_run_flip(gold_text)
        else:
            raw = _call_client(client, _flip_messages(question, gold))
            reply = _parse_json_object(raw)
    except (requests.RequestException, ValueError, KeyError, TypeError):
        return None, "teacher_error"
    edited = _string_field(reply, "edited")
    changed_from = _string_field(reply, "changed_from")
    changed_to = _string_field(reply, "changed_to")
    if edited is None or changed_from is None or changed_to is None:
        return None, "bad_reply"
    ok, reason = _flip_ok(edited, changed_from, changed_to)
    if not ok:
        return None, reason
    trial = list(records)
    trial[slot] = dict(gold, text=edited)
    return (
        _make_row(
            row, question, trial, "", "minimal_edit_flip", "answer"
        ),
        None,
    )


def build(
    rows: list[dict[str, Any]],
    passages: list[dict[str, Any]],
    client: Any = None,
    dry_run: bool = False,
    limit: int | None = None,
) -> tuple[list[dict[str, Any]], dict[str, Any]]:
    """Build the three variants for every answerable row."""
    by_text, by_header, by_case = _index_passages(passages)
    rng = random.Random(0)
    out_rows: list[dict[str, Any]] = []
    counts = {name: 0 for name in VARIANTS}
    skipped: dict[str, int] = {}
    seen = 0

    for row in rows:
        if str((row.get("meta") or {}).get("kind")) != "answer":
            skipped["input:not_answer"] = skipped.get("input:not_answer", 0) + 1
            continue
        if limit is not None and seen >= limit:
            break
        seen += 1

        question = _question_of(row)
        records = _row_records(row, by_text, by_header)
        gold_index = (row.get("meta") or {}).get("gold_index")
        if (
            not question
            or not records
            or not isinstance(gold_index, int)
            or not 1 <= gold_index <= len(records)
        ):
            skipped["input:bad_row"] = skipped.get("input:bad_row", 0) + 1
            continue

        builders = (
            (
                "same_case",
                lambda: _same_case(
                    row,
                    question,
                    records,
                    by_case,
                    gold_index,
                    client,
                    dry_run,
                    rng,
                ),
            ),
            (
                "minimal_edit_remove",
                lambda: _minimal_edit_remove(
                    row, question, records, gold_index, client, dry_run
                ),
            ),
            (
                "minimal_edit_flip",
                lambda: _minimal_edit_flip(
                    row, question, records, gold_index, client, dry_run
                ),
            ),
        )
        for name, builder in builders:
            variant, reason = builder()
            if variant is not None:
                out_rows.append(variant)
                counts[name] += 1
            else:
                key = f"{name}:{reason or 'unknown'}"
                skipped[key] = skipped.get(key, 0) + 1

    return out_rows, {"variants": counts, "skipped": skipped}


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--rows", required=True, help="grounded rows jsonl")
    parser.add_argument("--passages", required=True)
    parser.add_argument("--out", required=True)
    parser.add_argument("--limit", type=int, default=0)
    parser.add_argument("--dry-run", action="store_true")
    args = parser.parse_args(argv)

    rows = _read_jsonl(args.rows)
    passages = _read_jsonl(args.passages)
    client = None if args.dry_run else OpenAICompatClient()
    limit = args.limit if args.limit > 0 else None
    out_rows, stats = build(
        rows,
        passages,
        client=client,
        dry_run=args.dry_run,
        limit=limit,
    )
    _write_jsonl(args.out, out_rows)
    print(json.dumps(stats))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
