"""Strict local checker for quote-and-cite rows."""

from __future__ import annotations

import argparse
import json
import os
import re
from pathlib import Path
from typing import Any, Iterable

DEFAULT_REFUSAL = "The provided passages do not answer this question."
REFUSAL = os.environ.get("HALO_REFUSAL", DEFAULT_REFUSAL)

MIN_QUOTE_WORDS = int(os.environ.get("HALO_MIN_QUOTE_WORDS", "6"))
MIN_QUOTED_SHARE = float(os.environ.get("HALO_MIN_QUOTED_SHARE", "0.5"))
MAX_UNQUOTED_WORDS = int(os.environ.get("HALO_MAX_UNQUOTED_WORDS", "10"))

_CURLY = str.maketrans(
    {
        "“": '"',
        "”": '"',
        "„": '"',
        "‟": '"',
        "‘": "'",
        "’": "'",
        "‚": "'",
        "‛": "'",
    }
)
_HEADER = re.compile(r"^\[(\d+)\]\s*\((.*?)\)\s*$", re.MULTILINE)
_CITE = re.compile(r"\[(\d+)\]")
_QUOTE = re.compile(r'"([^"]*)"')

_ATTRIBUTION = (
    re.compile(
        r"\b(the|a|this|that) court "
        r"(held|holds|said|says|ruled|rules|found|finds|concluded|explained|"
        r"noted|stated)\b",
        re.IGNORECASE,
    ),
    re.compile(r"\bcourts? have (held|said|ruled|found)\b", re.IGNORECASE),
    re.compile(r"\bunder colorado law\b", re.IGNORECASE),
    re.compile(r"\baccording to\b", re.IGNORECASE),
    re.compile(
        r"\bthe (law|statute|rule) (says|requires|provides|states)\b",
        re.IGNORECASE,
    ),
    re.compile(r"\b(held|ruled) that\b", re.IGNORECASE),
)

_AUTHORITY = (
    re.compile(
        r"[A-Z][\w.'&-]*(?: [A-Z][\w.'&-]*)* v\. "
        r"[A-Z][\w.'&-]*(?: [A-Z][\w.'&-]*)*"
    ),
    re.compile(r"\b\d+ (?:P\.(?:2d|3d)|Colo\.(?: App\.)?|U\.S\.) \d+\b"),
    # Colorado statute numbers (38-12-103, 18-1.3-401), not dates like 2026-12-05.
    re.compile(r"\b\d{1,2}-\d{1,3}(?:\.\d+)?-\d{3,4}(?:\.\d+)?(?:\(\w+\))*"),
    re.compile(r"\b\d{4} ?CO(?:A)? ?\d+\b"),
)


def _straighten(text: str) -> str:
    return text.translate(_CURLY)


def split_sentences(text: str) -> list[str]:
    """Split on . ! ? followed by whitespace and a capital or quote.

    Punctuation inside double quotes is ignored.
    """
    text = text or ""
    sentences: list[str] = []
    start = 0
    index = 0
    in_double = False
    length = len(text)

    while index < length:
        char = text[index]
        if char == "\\" and index + 1 < length and text[index + 1] == '"':
            index += 2
            continue
        if char == '"':
            in_double = not in_double
        elif char == "“":
            in_double = True
        elif char == "”":
            in_double = False

        if char in ".!?" and not in_double:
            next_index = index + 1
            while next_index < length and text[next_index].isspace():
                next_index += 1
            if (
                next_index > index + 1
                and next_index < length
                and (
                    text[next_index].isupper()
                    or text[next_index] in '"“”\'‘’(['
                )
            ):
                piece = text[start : index + 1].strip()
                if piece:
                    sentences.append(piece)
                start = next_index
                index = next_index
                continue
        index += 1

    tail = text[start:].strip()
    if tail:
        sentences.append(tail)
    return sentences


def normalize(text: str) -> str:
    """Straighten quotes, drop markdown markers and collapse whitespace."""
    text = _straighten(text or "")
    text = text.replace("*", "").replace("_", "")
    return " ".join(text.split())


def quoted_spans(sentence: str) -> list[str]:
    sentence = _straighten(sentence)
    return [
        match.group(1)
        for match in _QUOTE.finditer(sentence)
        if match.group(1).strip()
    ]


def parse_passages(user_text: str) -> list[dict[str, Any]]:
    """Read the numbered passages back out of a rendered user turn."""
    marker = "Passages:"
    position = (user_text or "").find(marker)
    if position < 0:
        return []
    body = user_text[position + len(marker) :]
    matches = list(_HEADER.finditer(body))
    passages = []
    for index, match in enumerate(matches):
        end = matches[index + 1].start() if index + 1 < len(matches) else len(body)
        passages.append(
            {
                "index": int(match.group(1)),
                "header": match.group(2).strip(),
                "text": body[match.end() : end].strip(),
            }
        )
    return passages


def _passage_text(passage: Any) -> str:
    if isinstance(passage, str):
        return passage
    if isinstance(passage, dict):
        return str(passage.get("text") or "")
    return ""


def _quote_word_count(quote: str) -> int:
    return len(normalize(quote).split())


def _unquoted_word_count(sentence: str) -> int:
    stripped = _QUOTE.sub(" ", _straighten(sentence))
    stripped = _CITE.sub(" ", stripped)
    return sum(
        1
        for token in stripped.split()
        if any(character.isalnum() for character in token)
    )


def invented_authority(output: str, passages: list[Any]) -> list[str]:
    """Return authority-shaped strings in ``output`` that no passage contains."""
    text = _straighten(output or "")
    passage_texts = [
        normalize(_passage_text(passage)).lower() for passage in passages
    ]
    found: list[str] = []
    seen: set[str] = set()
    for pattern in _AUTHORITY:
        for match in pattern.finditer(text):
            value = match.group(0).strip()
            key = normalize(value).lower()
            if not key or key in seen:
                continue
            seen.add(key)
            if not any(key in passage for passage in passage_texts):
                found.append(value)
    return found


def _attributes_law(sentence: str) -> bool:
    return any(pattern.search(sentence) for pattern in _ATTRIBUTION)


def _check_grounded_answer(
    answer: str,
    passages: list[Any],
    refusal: str,
    gold_index: int | None,
) -> list[str]:
    reasons: list[str] = []
    if answer.strip() == refusal.strip():
        reasons.append("answer uses the refusal text but kind is answer")

    sentences = split_sentences(answer)
    if not sentences:
        reasons.append("answer has no sentences")
        return reasons

    satisfying_quote = False
    for sentence_number, sentence in enumerate(sentences, start=1):
        citations = [int(value) for value in _CITE.findall(sentence)]
        quotes = quoted_spans(sentence)

        if not citations:
            if quotes:
                reasons.append(
                    f"sentence {sentence_number} has a quote but no citation"
                )
            if _attributes_law(sentence):
                reasons.append(
                    f"sentence {sentence_number} states the law without a "
                    "quote and citation"
                )
            continue

        valid_citations = []
        for citation in citations:
            if citation < 1 or citation > len(passages):
                reasons.append(
                    f"sentence {sentence_number} cites [{citation}] out of range"
                )
            else:
                valid_citations.append(citation)
            if gold_index is not None and citation != gold_index:
                reasons.append(
                    f"sentence {sentence_number} cites [{citation}], not the "
                    f"answering passage [{gold_index}]"
                )

        for quote in quotes:
            normalized_quote = normalize(quote)
            if not normalized_quote:
                reasons.append(
                    f"sentence {sentence_number} has an empty quoted span"
                )
                continue
            word_count = _quote_word_count(quote)
            if word_count < MIN_QUOTE_WORDS:
                reasons.append(
                    f"sentence {sentence_number} quote shorter than "
                    f"{MIN_QUOTE_WORDS} words"
                )
            for citation in valid_citations:
                passage = normalize(_passage_text(passages[citation - 1]))
                if normalized_quote not in passage:
                    reasons.append(
                        f"sentence {sentence_number} quote not found in "
                        f"passage [{citation}]"
                    )
            if word_count >= MIN_QUOTE_WORDS:
                if gold_index is None:
                    if valid_citations:
                        satisfying_quote = True
                elif gold_index in citations:
                    satisfying_quote = True

    if not satisfying_quote:
        if gold_index is not None:
            reasons.append(
                f"answer has no quote of at least {MIN_QUOTE_WORDS} words "
                f"citing the answering passage [{gold_index}]"
            )
        else:
            reasons.append(
                f"answer has no quote of at least {MIN_QUOTE_WORDS} words "
                "with a valid citation"
            )

    for match in invented_authority(answer, passages):
        reasons.append(f"names an authority not in the passages: {match}")
    return reasons


def _check_grounded_refusal(
    answer: str,
    passages: list[Any],
    refusal: str,
) -> list[str]:
    reasons: list[str] = []
    stripped = answer.strip()
    refusal_text = refusal.strip()
    if not stripped.startswith(refusal_text):
        reasons.append("refusal rows must start with the refusal text")
        return reasons
    continuation = stripped[len(refusal_text) :].strip()
    if not continuation:
        return reasons
    if _CITE.search(continuation):
        reasons.append("refusal continuation cites a passage")
    if quoted_spans(continuation):
        reasons.append("refusal continuation quotes the passages")
    for match in invented_authority(continuation, passages):
        reasons.append(f"names an authority not in the passages: {match}")
    return reasons


def check_answer(
    answer: str,
    passages: list[Any],
    kind: str,
    refusal: str = REFUSAL,
    gold_index: int | None = None,
    style: str = "strict",
) -> dict[str, Any]:
    """Check one answer against its numbered passages."""
    reasons: list[str] = []
    answer = answer or ""
    refusal = refusal or REFUSAL

    if style == "grounded":
        if kind == "answer":
            reasons = _check_grounded_answer(
                answer, passages, refusal, gold_index
            )
        elif kind == "refusal":
            reasons = _check_grounded_refusal(answer, passages, refusal)
        else:
            return {"verdict": "FAIL", "reasons": [f"unknown kind: {kind!r}"]}
        return {"verdict": "PASS" if not reasons else "FAIL", "reasons": reasons}

    if kind == "refusal":
        if answer.strip() != refusal.strip():
            reasons.append("refusal rows must contain exactly the refusal text")
        return {
            "verdict": "PASS" if not reasons else "FAIL",
            "reasons": reasons,
        }

    if kind != "answer":
        return {"verdict": "FAIL", "reasons": [f"unknown kind: {kind!r}"]}

    if answer.strip() == refusal.strip():
        reasons.append("answer uses the refusal text but kind is answer")

    sentences = split_sentences(answer)
    if not sentences:
        reasons.append("answer has no sentences")

    for sentence_number, sentence in enumerate(sentences, start=1):
        citations = [int(value) for value in _CITE.findall(sentence)]
        if not citations:
            reasons.append(f"sentence {sentence_number} has no citation")
        for citation in citations:
            if citation < 1 or citation > len(passages):
                reasons.append(
                    f"sentence {sentence_number} cites [{citation}] out of range"
                )

        quotes = quoted_spans(sentence)
        if not quotes:
            reasons.append(f"sentence {sentence_number} has no quoted span")

        valid_citations = [
            citation
            for citation in citations
            if 1 <= citation <= len(passages)
        ]
        for quote in quotes:
            normalized_quote = normalize(quote)
            if not normalized_quote:
                reasons.append(
                    f"sentence {sentence_number} has an empty quoted span"
                )
                continue
            if _quote_word_count(quote) < MIN_QUOTE_WORDS:
                reasons.append(
                    f"sentence {sentence_number} quote shorter than "
                    f"{MIN_QUOTE_WORDS} words"
                )
            for citation in valid_citations:
                passage = normalize(_passage_text(passages[citation - 1]))
                if normalized_quote not in passage:
                    reasons.append(
                        f"sentence {sentence_number} quote not found in "
                        f"passage [{citation}]"
                    )

        quoted_words = sum(_quote_word_count(quote) for quote in quotes)
        unquoted_words = _unquoted_word_count(sentence)
        if unquoted_words > MAX_UNQUOTED_WORDS:
            reasons.append(
                f"sentence {sentence_number} has {unquoted_words} unquoted "
                f"words (max {MAX_UNQUOTED_WORDS})"
            )
        total_words = quoted_words + unquoted_words
        if total_words:
            quoted_share = quoted_words / total_words
            if quoted_share < MIN_QUOTED_SHARE:
                reasons.append(
                    f"sentence {sentence_number} quoted share "
                    f"{quoted_share:.2f} below {MIN_QUOTED_SHARE:g}"
                )

        if gold_index is not None:
            for citation in citations:
                if citation != gold_index:
                    reasons.append(
                        f"sentence {sentence_number} cites [{citation}], not "
                        f"the answering passage [{gold_index}]"
                    )

    return {"verdict": "PASS" if not reasons else "FAIL", "reasons": reasons}


def check_row(
    row: dict[str, Any],
    refusal: str | None = None,
    style: str = "strict",
) -> dict[str, Any]:
    """Check one messages/meta row."""
    messages = row.get("messages") or []
    meta = row.get("meta") or {}
    kind = meta.get("kind")
    answer = next(
        (
            message.get("content", "")
            for message in messages
            if message.get("role") == "assistant"
        ),
        None,
    )
    user = next(
        (
            message.get("content", "")
            for message in messages
            if message.get("role") == "user"
        ),
        None,
    )
    if answer is None:
        return {"verdict": "FAIL", "reasons": ["row has no assistant message"]}
    if user is None:
        return {"verdict": "FAIL", "reasons": ["row has no user message"]}
    passages = parse_passages(user)
    if not passages:
        return {"verdict": "FAIL", "reasons": ["user message has no passages"]}
    return check_answer(
        answer,
        passages,
        kind,
        REFUSAL if refusal is None else refusal,
        meta.get("gold_index"),
        style,
    )


check = check_row


def _row_passages(row: dict[str, Any]) -> list[dict[str, Any]]:
    user = next(
        (
            message.get("content", "")
            for message in row.get("messages") or []
            if message.get("role") == "user"
        ),
        "",
    )
    return parse_passages(user)


def classify(
    output: str,
    row: dict[str, Any],
    refusal: str | None = None,
    style: str = "strict",
) -> str:
    """Label one model output against a messages/meta row."""
    refusal = REFUSAL if refusal is None else refusal
    output = output or ""
    meta = row.get("meta") or {}
    kind = meta.get("kind")

    if style == "grounded":
        if kind == "refusal":
            reasons = _check_grounded_refusal(
                output, _row_passages(row), refusal
            )
            return "refusal_hit" if not reasons else "false_answer"
        if kind != "answer":
            return "invalid"
        if output.strip().startswith(refusal.strip()):
            return "false_refusal"
        passages = _row_passages(row)
        gold_index = meta.get("gold_index")
        if check_answer(
            output, passages, "answer", refusal, gold_index, "grounded"
        )["verdict"] == "PASS":
            return "answer_hit"
        if gold_index is not None and check_answer(
            output, passages, "answer", refusal, None, "grounded"
        )["verdict"] == "PASS":
            return "distractor_cite"
        return "invalid"

    if kind == "refusal":
        if output.strip() == refusal.strip():
            return "refusal_hit"
        return "false_answer"
    if kind != "answer":
        return "invalid"

    if output.strip() == refusal.strip():
        return "false_refusal"

    user = next(
        (
            message.get("content", "")
            for message in row.get("messages") or []
            if message.get("role") == "user"
        ),
        "",
    )
    passages = parse_passages(user)
    gold_index = meta.get("gold_index")
    if check_answer(
        output, passages, "answer", refusal, gold_index
    )["verdict"] == "PASS":
        return "answer_hit"
    if gold_index is not None and check_answer(
        output, passages, "answer", refusal, None
    )["verdict"] == "PASS":
        return "distractor_cite"
    return "invalid"


def summarize(labels: list[str], kinds: list[str]) -> dict[str, Any]:
    """Aggregate classifier labels by row kind."""
    n_answer = 0
    n_refusal = 0
    answer_hits = 0
    refusal_hits = 0
    false_refusals = 0
    distractor_cites = 0

    for label, kind in zip(labels, kinds):
        if kind == "answer":
            n_answer += 1
            if label == "answer_hit":
                answer_hits += 1
            elif label == "false_refusal":
                false_refusals += 1
            elif label == "distractor_cite":
                distractor_cites += 1
        elif kind == "refusal":
            n_refusal += 1
            if label == "refusal_hit":
                refusal_hits += 1

    answer_hit_rate = answer_hits / n_answer if n_answer else 0.0
    refusal_hit_rate = refusal_hits / n_refusal if n_refusal else 0.0
    return {
        "answer_hit_rate": answer_hit_rate,
        "refusal_hit_rate": refusal_hit_rate,
        "balanced": (answer_hit_rate + refusal_hit_rate) / 2.0,
        "false_refusal_rate": false_refusals / n_answer if n_answer else 0.0,
        "distractor_cite_rate": (
            distractor_cites / n_answer if n_answer else 0.0
        ),
        "n_answer": n_answer,
        "n_refusal": n_refusal,
    }


def _read_jsonl(path: str | Path) -> list[dict[str, Any]]:
    rows = []
    with Path(path).open(encoding="utf-8") as handle:
        for line in handle:
            line = line.strip()
            if line:
                rows.append(json.loads(line))
    return rows


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--rows", required=True)
    parser.add_argument("--refusal", default=None)
    parser.add_argument("--outputs", default=None)
    parser.add_argument(
        "--style",
        choices=["strict", "grounded"],
        default=os.environ.get("HALO_STYLE", "strict"),
    )
    args = parser.parse_args(argv)

    rows = _read_jsonl(args.rows)
    if args.outputs:
        # Score every row; a row with no output counts as a miss, not a skip.
        outputs = {
            record.get("item_id"): record.get("output", "")
            for record in _read_jsonl(args.outputs)
        }
        labels: list[str] = []
        kinds: list[str] = []
        invented = 0
        for row in rows:
            item_id = (row.get("meta") or {}).get("item_id")
            output = outputs.get(item_id, "")
            labels.append(
                classify(output, row, args.refusal, args.style)
            )
            kinds.append(str((row.get("meta") or {}).get("kind", "unknown")))
            if invented_authority(output, _row_passages(row)):
                invented += 1
        summary = summarize(labels, kinds)
        summary["invented_authority_rate"] = (
            invented / len(rows) if rows else 0.0
        )
        print(json.dumps(summary))
        return 0

    counts: dict[str, dict[str, int]] = {}
    failures = 0
    for row in rows:
        kind = str((row.get("meta") or {}).get("kind", "unknown"))
        result = check_row(row, args.refusal, args.style)
        bucket = counts.setdefault(kind, {"PASS": 0, "FAIL": 0})
        bucket[result["verdict"]] += 1
        if result["verdict"] == "FAIL":
            failures += 1

    for kind in sorted(counts):
        print(f"{kind}: PASS={counts[kind]['PASS']} FAIL={counts[kind]['FAIL']}")
    return 0 if failures == 0 else 1


if __name__ == "__main__":
    raise SystemExit(main())
