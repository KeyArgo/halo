"""Turn passages into quote-and-cite or refuse training rows."""

from __future__ import annotations

import argparse
import copy
import hashlib
import json
import os
import random
import re
from pathlib import Path
from typing import Any, Iterable

import requests

from .check import (
    MAX_UNQUOTED_WORDS,
    MIN_QUOTE_WORDS,
    check_answer,
    normalize,
    quoted_spans,
    split_sentences,
)

DEFAULT_SYSTEM = (
    "Answer only from the passages. Quote the passage for every claim and cite [n]. "
    "If the passages don't answer it, say so."
)
DEFAULT_REFUSAL = "The provided passages do not answer this question."
SYSTEM_PROMPT = os.environ.get("HALO_SYSTEM", DEFAULT_SYSTEM)
SYSTEM = SYSTEM_PROMPT
REFUSAL = os.environ.get("HALO_REFUSAL", DEFAULT_REFUSAL)
JURISDICTION = os.environ.get("HALO_JURISDICTION", "Colorado")
GROUNDED_SYSTEM_PROMPT = (
    "Answer helpfully from the passages. Explain in plain English and suggest "
    "practical next steps. Whenever you state what a court or the law says, "
    "quote the passage word for word in double quotes and cite it like [n]. "
    "Never name a case, statute or rule that is not in the passages. If the "
    "passages don't answer the question, start with: The provided passages do "
    "not answer this question. Then you may say what kind of source to look "
    "for, without naming any case or statute."
)

DISTRACTOR_COUNT = 3


def _read_jsonl(path: str | Path) -> list[dict[str, Any]]:
    rows = []
    with Path(path).open(encoding="utf-8") as handle:
        for line in handle:
            line = line.strip()
            if line:
                rows.append(json.loads(line))
    return rows


def _write_jsonl(path: str | Path, rows: Iterable[dict[str, Any]]) -> None:
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8") as handle:
        for row in rows:
            handle.write(json.dumps(row, ensure_ascii=False) + "\n")


def _item_id(passage_id: str, kind: str) -> str:
    return hashlib.sha1(f"{passage_id}:{kind}".encode("utf-8")).hexdigest()[:12]


def _pick(
    rng: random.Random,
    candidates: list[dict[str, Any]],
    count: int,
    used_cases: set[str],
    used_ids: set[str],
) -> list[dict[str, Any]]:
    if count <= 0:
        return []
    pool = [
        item
        for item in candidates
        if item.get("case_id") not in used_cases
        and item.get("passage_id") not in used_ids
    ]
    pool.sort(key=lambda item: str(item.get("passage_id", "")))
    rng.shuffle(pool)
    picked = []
    for item in pool:
        if item.get("case_id") in used_cases or item.get("passage_id") in used_ids:
            continue
        picked.append(item)
        used_cases.add(item["case_id"])
        used_ids.add(item["passage_id"])
        if len(picked) == count:
            break
    return picked


_WORD = re.compile(r"[a-z]{4,}")


def _content_words(text: str) -> set[str]:
    return set(_WORD.findall(str(text or "").lower()))


def _hard_negative(
    gold: dict[str, Any],
    candidates: list[dict[str, Any]],
    used_cases: set[str],
    used_ids: set[str],
) -> list[dict[str, Any]]:
    """Pick the other-case passage that shares the most words with the gold one.

    A look-alike on the same topic makes the refusal twin hard: the model has
    to notice that the passage discusses the issue but does not answer it.
    """
    gold_words = _content_words(gold.get("text"))
    best = None
    best_score = -1.0
    for item in sorted(candidates, key=lambda row: str(row.get("passage_id", ""))):
        if item.get("case_id") in used_cases or item.get("passage_id") in used_ids:
            continue
        words = _content_words(item.get("text"))
        union = gold_words | words
        score = len(gold_words & words) / len(union) if union else 0.0
        if score > best_score:
            best, best_score = item, score
    if best is None:
        return []
    used_cases.add(best.get("case_id"))
    used_ids.add(best.get("passage_id"))
    return [best]


def build_item(
    gold: dict[str, Any],
    pool: list[dict[str, Any]],
) -> dict[str, Any] | None:
    """Build one item with three distractors and a spare refusal distractor."""
    gold_case = gold.get("case_id")
    gold_id = gold.get("passage_id")
    if not gold_case or not gold_id:
        return None

    rng = random.Random(f"halo-co-distractors:{gold_id}")
    same_seed = [
        item
        for item in pool
        if item.get("case_id") != gold_case and item.get("seed") == gold.get("seed")
    ]
    other_seed = [
        item
        for item in pool
        if item.get("case_id") != gold_case and item.get("seed") != gold.get("seed")
    ]

    used_cases = {gold_case}
    used_ids = {gold_id}
    distractors = _pick(rng, same_seed, DISTRACTOR_COUNT, used_cases, used_ids)
    if len(distractors) < DISTRACTOR_COUNT:
        distractors += _pick(
            rng,
            other_seed,
            DISTRACTOR_COUNT - len(distractors),
            used_cases,
            used_ids,
        )
    if len(distractors) < DISTRACTOR_COUNT:
        return None

    spare = _hard_negative(gold, same_seed, used_cases, used_ids)
    if not spare:
        spare = _pick(rng, other_seed, 1, used_cases, used_ids)

    order = [copy.deepcopy(gold)] + [copy.deepcopy(item) for item in distractors]
    random.Random(f"halo-co-order:{gold_id}").shuffle(order)
    gold_index = next(
        index
        for index, item in enumerate(order, start=1)
        if item.get("passage_id") == gold_id
    )

    return {
        "item_id": _item_id(gold_id, "answer"),
        "passage_id": gold_id,
        "case_id": gold_case,
        "split": None,
        "seed": gold.get("seed", ""),
        "gold_index": gold_index,
        "kind": "answer",
        "question": None,
        "passages": order,
        "refusal_passage": copy.deepcopy(spare[0]) if spare else None,
    }


def render_user(question: str, passages: list[dict[str, Any]]) -> str:
    """Render the user turn with numbered passages."""
    parts = [f"Question: {question}", "", "Passages:"]
    for index, passage in enumerate(passages, start=1):
        title = (
            passage.get("case_title")
            or passage.get("title")
            or "Unknown case"
        ).strip()
        date = (passage.get("date") or "n.d.").strip()
        parts.append(f"[{index}] ({title}, {date})")
        parts.append(str(passage.get("text") or "").strip())
        parts.append("")
    return "\n".join(parts).rstrip()


def _spare_contains_answer(spare: dict[str, Any] | None, answer: str) -> bool:
    text = normalize(_passage_text_of(spare))
    return any(normalize(quote) in text for quote in quoted_spans(answer))


def _passage_text_of(passage: dict[str, Any] | None) -> str:
    return str((passage or {}).get("text") or "")


def make_refusal_variant(item: dict[str, Any]) -> dict[str, Any]:
    """Replace the gold passage with one more distractor and refuse."""
    spare = item.get("refusal_passage")
    if not spare:
        raise ValueError("item has no spare distractor for a refusal variant")
    variant = copy.deepcopy(item)
    gold_slot = variant["gold_index"] - 1
    variant["passages"][gold_slot] = copy.deepcopy(spare)
    variant["kind"] = "refusal"
    variant["item_id"] = _item_id(item["passage_id"], "refusal")
    variant["answer"] = REFUSAL
    return variant


def _teacher_messages(
    item: dict[str, Any],
    style: str = "strict",
) -> list[dict[str, str]]:
    gold = item["passages"][item["gold_index"] - 1]
    number = item["gold_index"]
    title = (
        gold.get("case_title") or gold.get("title") or "Unknown case"
    ).strip()
    date = (gold.get("date") or "n.d.").strip()
    if style == "grounded":
        system = (
            "You write one question and a short, grounded answer from a single "
            "legal passage. Return only strict JSON."
        )
        user = (
            f"Passage [{number}] ({title}, {date}):\n"
            f"{str(gold.get('text') or '').strip()}\n\n"
            'Return strict JSON with exactly three string fields: '
            '{"question": "...", "answer": "...", "where_to_look": "..."}.\n'
            f"The question must be a plain-English question a {JURISDICTION} resident "
            "or lawyer might ask that this passage answers. The answer must be "
            "2-5 sentences, helpful and plain. At least one sentence must "
            f"contain a verbatim quote of at least {MIN_QUOTE_WORDS} "
            "consecutive words from the passage in double quotes, followed by "
            f"[{number}]. Any sentence that says what the court or the law "
            "says must quote the passage and cite it. You may add one "
            "practical next step. Never name a case, statute or rule that is "
            "not in the passage. where_to_look must be one sentence telling "
            f"someone what kind of {JURISDICTION} source to look for on this "
            "question, naming no case, statute number or court opinion. "
            "Good answer: "
            f'The passage states "the landlord must return the deposit within '
            f'one month after the lease ends" [{number}]. Keep your receipt.'
        )
        return [
            {"role": "system", "content": system},
            {"role": "user", "content": user},
        ]
    system = (
        "You write one question and a short quote-grounded answer from a single "
        "legal passage. Return only strict JSON."
    )
    user = (
        f"Passage [{number}] ({title}, {date}):\n"
        f"{str(gold.get('text') or '').strip()}\n\n"
        'Return strict JSON with exactly two string fields: '
        '{"question": "...", "answer": "..."}.\n'
        f"The question must be a plain-English question a {JURISDICTION} resident or "
        "lawyer might ask that this passage answers. The answer must be 1-3 "
        "sentences. Every sentence must contain a verbatim quote from the "
        f"passage in double quotes, followed by [{number}]. Use no other "
        "passage and add no text outside the JSON.\n"
        f"Quote at least {MIN_QUOTE_WORDS} consecutive words per quote, and "
        "cite only the passage that answers.\n"
        f"Keep your own words to at most {MAX_UNQUOTED_WORDS - 2} per sentence: "
        "most of each sentence must be the quote itself. Good: "
        f'The court held that "the landlord must return the deposit within one '
        f'month after the lease ends" [{number}].'
    )
    return [
        {"role": "system", "content": system},
        {"role": "user", "content": user},
    ]


def _parse_json_object(
    text: str,
    style: str = "strict",
) -> dict[str, Any]:
    text = text.strip()
    text = re.sub(r"^```(?:json)?\s*", "", text, flags=re.IGNORECASE)
    text = re.sub(r"\s*```$", "", text)
    start = text.find("{")
    end = text.rfind("}")
    if start < 0 or end < start:
        raise ValueError("teacher response did not contain a JSON object")
    value = json.loads(text[start : end + 1])
    if not isinstance(value, dict):
        raise ValueError("teacher response JSON was not an object")
    question = value.get("question")
    answer = value.get("answer")
    if not isinstance(question, str) or not question.strip():
        raise ValueError("teacher response is missing a question")
    if not isinstance(answer, str) or not answer.strip():
        raise ValueError("teacher response is missing an answer")
    parsed = {"question": question.strip(), "answer": answer.strip()}
    if style == "grounded":
        where_to_look = value.get("where_to_look")
        if not isinstance(where_to_look, str) or not where_to_look.strip():
            raise ValueError("teacher response is missing where_to_look")
        parsed["where_to_look"] = where_to_look.strip()
    return parsed


def _call_client(client: Any, messages: list[dict[str, str]]) -> str:
    if hasattr(client, "complete"):
        output = client.complete(messages)
    elif callable(client):
        output = client(messages)
    elif hasattr(client, "chat") and hasattr(client.chat, "completions"):
        response = client.chat.completions.create(
            model=os.environ.get("GEN_MODEL", ""),
            messages=messages,
            temperature=0,
        )
        output = response.choices[0].message.content
    else:
        raise TypeError("client must be callable or expose complete()")
    if not isinstance(output, str):
        raise TypeError("client returned a non-string response")
    return output


class OpenAICompatClient:
    """Minimal OpenAI-compatible chat client."""

    def __init__(
        self,
        base_url: str | None = None,
        model: str | None = None,
        api_key: str | None = None,
    ) -> None:
        self.base_url = (base_url or os.environ.get("GEN_BASE_URL", "")).rstrip("/")
        self.model = model or os.environ.get("GEN_MODEL", "")
        self.api_key = (
            api_key if api_key is not None else os.environ.get("GEN_API_KEY", "")
        )
        if not self.base_url or not self.model:
            raise ValueError("GEN_BASE_URL and GEN_MODEL must be set")

    def complete(self, messages: list[dict[str, str]]) -> str:
        url = self.base_url
        if not url.endswith("/chat/completions"):
            url += "/chat/completions"
        headers = {"Content-Type": "application/json"}
        if self.api_key:
            headers["Authorization"] = f"Bearer {self.api_key}"
        response = requests.post(
            url,
            headers=headers,
            json={
                "model": self.model,
                "messages": messages,
                "temperature": 0,
                # Reasoning teachers spend thousands of tokens before the answer;
                # too small a budget returns empty content.
                "max_tokens": int(os.environ.get("GEN_MAX_TOKENS", "12000")),
            },
            timeout=600,
        )
        response.raise_for_status()
        data = response.json()
        return data["choices"][0]["message"]["content"]


def generate(
    item: dict[str, Any],
    client: Any,
    style: str = "strict",
) -> dict[str, str]:
    """Ask the teacher for a question and a quote-grounded answer."""
    raw = _call_client(client, _teacher_messages(item, style))
    return _parse_json_object(raw, style)


def _dry_quote(text: str, minimum: int) -> str:
    """Pick a verbatim span of at least ``minimum`` words from ``text``."""
    for sentence in split_sentences(text):
        candidate = sentence.strip()
        if (
            candidate
            and not any(mark in candidate for mark in '"“”')
            and len(candidate.split()) >= minimum
        ):
            return candidate
    cleaned = str(text)
    for mark in '"“”':
        cleaned = cleaned.replace(mark, "\n")
    segments = [segment.split() for segment in cleaned.split("\n")]
    for words in segments:
        if len(words) >= minimum:
            return " ".join(words[:minimum])
    for words in segments:
        if words:
            return " ".join(words)
    return ""


def dry_run_generate(
    item: dict[str, Any],
    style: str = "strict",
) -> dict[str, str]:
    """Offline stand-in that quotes a long span of the gold passage."""
    gold = item["passages"][item["gold_index"] - 1]
    text = str(gold.get("text") or "")
    quote = _dry_quote(text, MIN_QUOTE_WORDS)
    if style == "grounded":
        answer = (
            "Here is what the passage says. "
            f'The passage states "{quote}" [{item["gold_index"]}].'
        )
        return {
            "question": "What does this passage say about the situation?",
            "answer": answer,
            "where_to_look": f"Look for {JURISDICTION} cases on this topic.",
        }
    answer = f'The passage states "{quote}" [{item["gold_index"]}].'
    return {
        "question": "What does this passage say about the situation?",
        "answer": answer,
    }


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--passages", required=True)
    parser.add_argument("--split", required=True)
    parser.add_argument("--n", type=int, default=200)
    parser.add_argument(
        "--start",
        type=int,
        default=0,
        help="skip this many gold passages first, so batches never overlap",
    )
    parser.add_argument(
        "--refusal-ratio",
        type=float,
        default=1.0,
        help="share of items that also get a refusal twin",
    )
    parser.add_argument("--out", required=True, help="rows.jsonl path or directory")
    parser.add_argument("--dry-run", action="store_true")
    parser.add_argument(
        "--style",
        choices=["strict", "grounded"],
        default="strict",
    )
    args = parser.parse_args(argv)

    passages = _read_jsonl(args.passages)
    split_map = json.loads(Path(args.split).read_text(encoding="utf-8"))
    eligible = [
        row
        for row in passages
        if split_map.get(row.get("case_id")) in ("train", "test")
    ]

    order = list(range(len(eligible)))
    random.Random("halo-co-item-pick-v1").shuffle(order)
    # Gold answers come only from the majority opinion, never a dissent or
    # concurrence; separate opinions can still appear as distractors.
    gold_pool = [
        eligible[index]
        for index in order
        if eligible[index].get("section", "majority") == "majority"
    ]
    chosen = gold_pool[max(args.start, 0) : max(args.start, 0) + max(args.n, 0)]

    # Distractors come only from the gold passage's own split, so no test-case
    # text ever appears inside a training row (and vice versa).
    by_split: dict[str, list[dict[str, Any]]] = {"train": [], "test": []}
    for row in eligible:
        by_split[split_map[row["case_id"]]].append(row)

    items = []
    for gold in chosen:
        item = build_item(gold, by_split[split_map[gold["case_id"]]])
        if item is None:
            continue
        item["split"] = split_map[gold["case_id"]]
        items.append(item)

    ratio = min(max(args.refusal_ratio, 0.0), 1.0)
    refusal_count = int(len(items) * ratio + 0.5)
    refusal_order = list(range(len(items)))
    random.Random("halo-co-refusal-pick-v1").shuffle(refusal_order)
    refusal_set = set(refusal_order[:refusal_count])

    client = None if args.dry_run else OpenAICompatClient()
    train_rows: list[dict[str, Any]] = []
    test_rows: list[dict[str, Any]] = []
    skipped: dict[str, int] = {}

    for index, item in enumerate(items):
        use_refusal = index in refusal_set and item.get("refusal_passage")
        try:
            generated = (
                dry_run_generate(item, args.style)
                if args.dry_run
                else generate(item, client, args.style)
            )
        except (requests.RequestException, ValueError, KeyError, TypeError) as exc:
            skipped["teacher_error"] = skipped.get("teacher_error", 0) + 1
            print(f"skip {item['item_id']}: teacher error: {exc}")
            continue
        verdict = check_answer(
            generated["answer"],
            item["passages"],
            "answer",
            REFUSAL,
            item["gold_index"],
            args.style,
        )
        if verdict["verdict"] != "PASS":
            skipped["check_fail"] = skipped.get("check_fail", 0) + 1
            print(f"skip {item['item_id']}: {verdict['reasons'][:2]}")
            continue
        question = generated["question"]
        item["question"] = question
        variants = [(item, "answer", generated["answer"])]
        # Refusal twin: same question, gold passage swapped for a look-alike.
        # Dropped if the look-alike happens to contain the answer's quotes.
        if use_refusal and not _spare_contains_answer(
            item["refusal_passage"], generated["answer"]
        ):
            variant = make_refusal_variant(item)
            refusal_answer = REFUSAL
            if args.style == "grounded":
                where = generated.get("where_to_look", "").strip()
                candidate = f"{REFUSAL} {where}".strip()
                if where and check_answer(
                    candidate,
                    variant["passages"],
                    "refusal",
                    REFUSAL,
                    None,
                    "grounded",
                )["verdict"] == "PASS":
                    refusal_answer = candidate
            variants.append((variant, "refusal", refusal_answer))
        elif use_refusal:
            skipped["twin_leak"] = skipped.get("twin_leak", 0) + 1

        system_prompt = (
            GROUNDED_SYSTEM_PROMPT
            if args.style == "grounded"
            else SYSTEM_PROMPT
        )
        for variant, kind, answer in variants:
            meta = {
                "item_id": variant["item_id"],
                "case_id": variant["case_id"],
                "split": variant["split"],
                "gold_index": variant["gold_index"],
                "kind": kind,
                "seed": variant["seed"],
            }
            if args.style == "grounded":
                meta["style"] = args.style
            row = {
                "messages": [
                    {"role": "system", "content": system_prompt},
                    {
                        "role": "user",
                        "content": render_user(question, variant["passages"]),
                    },
                    {"role": "assistant", "content": answer},
                ],
                "meta": meta,
            }
            if variant["split"] == "train":
                train_rows.append(row)
            else:
                test_rows.append(row)

    out_path = Path(args.out)
    if out_path.suffix != ".jsonl":
        out_path = out_path / "rows.jsonl"
    test_path = out_path.parent / "rows_test.jsonl"
    _write_jsonl(out_path, train_rows)
    _write_jsonl(test_path, test_rows)

    train_answers = sum(1 for row in train_rows if row["meta"]["kind"] == "answer")
    test_answers = sum(1 for row in test_rows if row["meta"]["kind"] == "answer")
    print(
        f"train={len(train_rows)} (answer={train_answers}, "
        f"refusal={len(train_rows) - train_answers})"
    )
    print(
        f"test={len(test_rows)} (answer={test_answers}, "
        f"refusal={len(test_rows) - test_answers})"
    )
    print(f"skipped={skipped}")
    print(f"wrote {out_path} and {test_path}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
