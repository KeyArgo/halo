"""Build metamorphic variants of quote-and-cite rows and score their consistency."""

from __future__ import annotations

import argparse
import copy
import json
import os
import random
import sys
from collections.abc import Callable
from typing import Any

import requests

from .check import classify, normalize, parse_passages
from .hard_twins import _question_of, _user_of
from .items import _read_jsonl, _write_jsonl

VARIANTS = (
    "shuffle",
    "number_swap",
    "evidence_removal",
    "distractor_flood",
    "paraphrase",
)
MAX_FLOOD = 4


def _render_user(question: str, passages: list[dict[str, Any]]) -> str:
    """Render the user turn the same way ``items.render_user`` does."""
    parts = [f"Question: {question}", "", "Passages:"]
    for index, passage in enumerate(passages, start=1):
        header = str(passage.get("header") or "Unknown case, n.d.").strip()
        parts.append(f"[{index}] ({header})")
        parts.append(str(passage.get("text") or "").strip())
        parts.append("")
    return "\n".join(parts).rstrip()


def _tag_passages(passages: list[dict[str, Any]]) -> list[dict[str, Any]]:
    return [dict(passage, _origin=passage.get("index")) for passage in passages]


def _gold_position(
    passages: list[dict[str, Any]], gold_index: int | None
) -> int | None:
    if gold_index is None:
        return None
    for position, passage in enumerate(passages, start=1):
        if passage.get("_origin") == gold_index:
            return position
    return None


def _candidate_passages(
    rows: list[dict[str, Any]],
) -> list[dict[str, Any]]:
    """Every non-gold passage in the input, tagged with its source row."""
    candidates = []
    for index, row in enumerate(rows):
        meta = row.get("meta") or {}
        kind = str(meta.get("kind") or "")
        gold_index = meta.get("gold_index")
        source_id = str(meta.get("item_id") or f"row{index}")
        for passage in parse_passages(_user_of(row)):
            if kind == "answer" and passage.get("index") == gold_index:
                continue
            candidates.append(
                {
                    "header": passage.get("header") or "",
                    "text": passage.get("text") or "",
                    "source_id": source_id,
                }
            )
    return candidates


def _flood_pool(
    parent_passages: list[dict[str, Any]],
    candidates: list[dict[str, Any]],
    parent_id: str,
) -> list[dict[str, Any]]:
    headers = {
        normalize(passage.get("header") or "") for passage in parent_passages
    }
    texts = {normalize(passage.get("text") or "") for passage in parent_passages}
    pool = []
    seen = set()
    for candidate in candidates:
        if candidate.get("source_id") == parent_id:
            continue
        header = normalize(candidate.get("header") or "")
        text = normalize(candidate.get("text") or "")
        if not text or header in headers or text in texts:
            continue
        key = (header, text)
        if key in seen:
            continue
        seen.add(key)
        pool.append(candidate)
    pool.sort(
        key=lambda item: (
            normalize(item.get("header") or ""),
            normalize(item.get("text") or ""),
        )
    )
    return pool


def _apply_variant(
    name: str,
    passages: list[dict[str, Any]],
    kind: str,
    gold_index: int | None,
    question: str,
    rng: random.Random,
    candidates: list[dict[str, Any]],
    parent_id: str,
    paraphraser: Callable[[str], str] | None,
) -> tuple[
    tuple[list[dict[str, Any]], str, int | None, str] | None, str | None
]:
    if name == "shuffle":
        tagged = _tag_passages(passages)
        if len(tagged) < 2:
            return None, "too_few_passages"
        original = [passage.get("_origin") for passage in tagged]
        rng.shuffle(tagged)
        if [passage.get("_origin") for passage in tagged] == original:
            tagged = tagged[1:] + tagged[:1]
        new_gold = _gold_position(tagged, gold_index) if kind == "answer" else None
        return (tagged, kind, new_gold, question), None

    if name == "number_swap":
        tagged = _tag_passages(passages)
        positions = [
            position
            for position, passage in enumerate(tagged)
            if not (kind == "answer" and passage.get("_origin") == gold_index)
        ]
        if len(positions) < 2:
            return None, "too_few_non_gold"
        first, second = rng.sample(positions, 2)
        tagged[first], tagged[second] = tagged[second], tagged[first]
        new_gold = _gold_position(tagged, gold_index) if kind == "answer" else None
        return (tagged, kind, new_gold, question), None

    if name == "evidence_removal":
        if kind != "answer":
            return None, "not_answer"
        tagged = [
            passage
            for passage in _tag_passages(passages)
            if passage.get("_origin") != gold_index
        ]
        if len(tagged) == len(passages):
            return None, "gold_not_found"
        if not tagged:
            return None, "no_passages_left"
        return (tagged, "refusal", None, question), None

    if name == "distractor_flood":
        tagged = _tag_passages(passages)
        pool = _flood_pool(passages, candidates, parent_id)
        if pool:
            additions = rng.sample(pool, min(MAX_FLOOD, len(pool)))
            for candidate in additions:
                tagged.append(
                    {
                        "header": candidate.get("header") or "",
                        "text": candidate.get("text") or "",
                        "_origin": None,
                    }
                )
        new_gold = _gold_position(tagged, gold_index) if kind == "answer" else None
        return (tagged, kind, new_gold, question), None

    if name == "paraphrase":
        try:
            rewritten = paraphraser(question) if paraphraser else ""
        except requests.RequestException:
            return None, "request_error"
        except (ValueError, KeyError, TypeError):
            return None, "bad_reply"
        rewritten = str(rewritten or "").strip()
        if not rewritten:
            return None, "empty_reply"
        return (
            _tag_passages(passages),
            kind,
            gold_index if kind == "answer" else None,
            rewritten,
        ), None

    return None, "unknown_variant"


def _make_row(
    parent: dict[str, Any],
    name: str,
    question: str,
    passages: list[dict[str, Any]],
    kind: str,
    gold_index: int | None,
    parent_id: str,
) -> dict[str, Any]:
    messages = []
    for message in parent.get("messages") or []:
        if message.get("role") == "assistant":
            continue
        message = copy.deepcopy(message)
        if message.get("role") == "user":
            message["content"] = _render_user(question, passages)
        messages.append(message)
    if not any(message.get("role") == "user" for message in messages):
        messages.append(
            {"role": "user", "content": _render_user(question, passages)}
        )

    meta = copy.deepcopy(parent.get("meta") or {})
    meta["variant"] = name
    meta["parent_id"] = parent_id
    meta["item_id"] = f"{parent_id}-{name}" if parent_id else name
    meta["kind"] = kind
    meta["gold_index"] = gold_index
    return {"messages": messages, "meta": meta}


def build(
    rows: list[dict[str, Any]],
    variants: list[str] | None = None,
    seed: int = 0,
    paraphraser: Callable[[str], str] | None = None,
) -> tuple[list[dict[str, Any]], dict[str, Any]]:
    """Build the requested variants for every usable row."""
    names = list(variants) if variants else list(VARIANTS)
    unknown = [name for name in names if name not in VARIANTS]
    if unknown:
        raise ValueError(f"unknown variants: {', '.join(unknown)}")

    candidates = _candidate_passages(rows)
    out_rows: list[dict[str, Any]] = []
    counts = dict.fromkeys(names, 0)
    skipped: dict[str, int] = {}
    notes: list[str] = []
    if "paraphrase" in names and paraphraser is None:
        notes.append("paraphrase skipped: no paraphrase endpoint")

    for index, row in enumerate(rows):
        meta = row.get("meta") or {}
        kind = str(meta.get("kind") or "")
        if kind not in {"answer", "refusal"}:
            skipped["input:unknown_kind"] = (
                skipped.get("input:unknown_kind", 0) + 1
            )
            continue
        passages = parse_passages(_user_of(row))
        if not passages:
            skipped["input:no_passages"] = (
                skipped.get("input:no_passages", 0) + 1
            )
            continue
        question = _question_of(row)
        if not question:
            skipped["input:no_question"] = (
                skipped.get("input:no_question", 0) + 1
            )
            continue
        gold_index = meta.get("gold_index")
        if kind == "answer" and not isinstance(gold_index, int):
            skipped["input:no_gold"] = skipped.get("input:no_gold", 0) + 1
            continue
        if kind == "refusal":
            gold_index = None
        parent_id = str(meta.get("item_id") or f"row{index}")

        for name in names:
            if name == "paraphrase" and paraphraser is None:
                continue
            rng = random.Random(
                f"halo-metamorphic:{seed}:{parent_id}:{name}"
            )
            result, reason = _apply_variant(
                name,
                passages,
                kind,
                gold_index,
                question,
                rng,
                candidates,
                parent_id,
                paraphraser,
            )
            if result is None:
                key = f"{name}:{reason or 'unknown'}"
                skipped[key] = skipped.get(key, 0) + 1
                continue
            new_passages, new_kind, new_gold, new_question = result
            out_rows.append(
                _make_row(
                    row,
                    name,
                    new_question,
                    new_passages,
                    new_kind,
                    new_gold,
                    parent_id,
                )
            )
            counts[name] += 1

    return out_rows, {"variants": counts, "skipped": skipped, "notes": notes}


def _paraphrase_question(
    endpoint: str,
    model: str,
    question: str,
    api_key: str | None = None,
    timeout: int = 120,
) -> str:
    url = endpoint.rstrip("/")
    if not url.endswith("/chat/completions"):
        url += "/chat/completions"
    headers = {"Content-Type": "application/json"}
    if api_key:
        headers["Authorization"] = f"Bearer {api_key}"
    messages = [
        {
            "role": "system",
            "content": (
                "Rewrite the user's question in different words without "
                "changing its meaning. Return only the rewritten question, "
                "with no commentary."
            ),
        },
        {"role": "user", "content": question},
    ]
    response = requests.post(
        url,
        headers=headers,
        json={
            "model": model,
            "messages": messages,
            "temperature": 0.3,
            "max_tokens": 256,
        },
        timeout=timeout,
    )
    response.raise_for_status()
    data = response.json()
    return data["choices"][0]["message"]["content"]


def make_paraphraser(
    endpoint: str,
    model: str,
    api_key: str | None = None,
) -> Callable[[str], str]:
    def _paraphrase(question: str) -> str:
        return _paraphrase_question(endpoint, model, question, api_key)

    return _paraphrase


def _expected_label(kind: str | None) -> str | None:
    if kind == "answer":
        return "answer_hit"
    if kind == "refusal":
        return "refusal_hit"
    return None


def _correct(
    output: str,
    row: dict[str, Any],
    style: str,
) -> tuple[bool, str]:
    kind = (row.get("meta") or {}).get("kind")
    label = classify(output, row, None, style)
    expected = _expected_label(kind)
    return (expected is not None and label == expected), label


def consistency(
    parent_rows: list[dict[str, Any]],
    variant_rows: list[dict[str, Any]],
    parent_outputs: dict[str, str],
    variant_outputs: dict[str, str],
    style: str = "grounded",
) -> dict[str, Any]:
    """Score variant outputs and how often parent and variant are both right."""
    parent_by_id: dict[str, dict[str, Any]] = {}
    for row in parent_rows:
        item_id = (row.get("meta") or {}).get("item_id")
        if item_id is not None:
            parent_by_id[str(item_id)] = row

    groups: dict[str, dict[str, int]] = {}
    warnings: list[str] = []
    for row in variant_rows:
        meta = row.get("meta") or {}
        name = str(meta.get("variant") or "unknown")
        variant_id = str(meta.get("item_id") or "")
        parent_id = str(meta.get("parent_id") or "")
        variant_ok, _ = _correct(
            variant_outputs.get(variant_id, ""), row, style
        )
        parent = parent_by_id.get(parent_id)
        if parent is None:
            warnings.append(f"variant {variant_id}: parent {parent_id} missing")
            parent_ok = False
        else:
            parent_ok, _ = _correct(
                parent_outputs.get(parent_id, ""), parent, style
            )
        group = groups.setdefault(
            name, {"n": 0, "variants": 0, "parents": 0, "joint": 0}
        )
        group["n"] += 1
        group["variants"] += int(variant_ok)
        group["parents"] += int(parent_ok)
        group["joint"] += int(parent_ok and variant_ok)

    report: dict[str, Any] = {"variants": {}}
    total = {"n": 0, "variants": 0, "parents": 0, "joint": 0}
    for name in sorted(groups):
        group = groups[name]
        n = group["n"]
        for key in total:
            total[key] += group[key]
        report["variants"][name] = {
            "n": n,
            "hit_rate": group["variants"] / n if n else 0.0,
            "parent_hit_rate": group["parents"] / n if n else 0.0,
            "joint_rate": group["joint"] / n if n else 0.0,
        }
    n = total["n"]
    report["overall"] = {
        "n": n,
        "hit_rate": total["variants"] / n if n else 0.0,
        "parent_hit_rate": total["parents"] / n if n else 0.0,
        "joint_rate": total["joint"] / n if n else 0.0,
    }
    if warnings:
        report["warnings"] = warnings
    return report


def _records_outputs(records: list[dict[str, Any]]) -> dict[str, str]:
    outputs: dict[str, str] = {}
    for record in records:
        meta = record.get("meta") or {}
        item_id = record.get("item_id") or meta.get("item_id")
        if item_id is None:
            continue
        if "output" in record:
            outputs[str(item_id)] = str(record.get("output") or "")
            continue
        assistant = next(
            (
                message
                for message in record.get("messages") or []
                if message.get("role") == "assistant"
            ),
            None,
        )
        if assistant is not None:
            outputs[str(item_id)] = str(assistant.get("content") or "")
    return outputs


def _records_rows(records: list[dict[str, Any]]) -> list[dict[str, Any]]:
    return [record for record in records if record.get("messages")]


def _build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--rows", required=True, help="input rows jsonl")
    parser.add_argument("--out", required=True, help="variant rows jsonl")
    parser.add_argument(
        "--variants",
        default=",".join(VARIANTS),
        help="comma-separated variant names",
    )
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--paraphrase-endpoint", default=None)
    parser.add_argument(
        "--model", default=os.environ.get("PARAPHRASE_MODEL", "")
    )
    parser.add_argument(
        "--api-key",
        default=(
            os.environ.get("PARAPHRASE_API_KEY")
            or os.environ.get("GEN_API_KEY", "")
        ),
    )
    parser.add_argument("--limit", type=int, default=0)
    return parser


def _build_main(argv: list[str]) -> int:
    parser = _build_parser()
    args = parser.parse_args(argv)
    names = [name.strip() for name in args.variants.split(",") if name.strip()]
    if not names:
        names = list(VARIANTS)
    unknown = [name for name in names if name not in VARIANTS]
    if unknown:
        parser.error(f"unknown variants: {', '.join(unknown)}")

    paraphraser = None
    if "paraphrase" in names and args.paraphrase_endpoint and args.model:
        paraphraser = make_paraphraser(
            args.paraphrase_endpoint, args.model, args.api_key
        )

    rows = _read_jsonl(args.rows)
    if args.limit > 0:
        rows = rows[: args.limit]
    out_rows, stats = build(rows, names, args.seed, paraphraser)
    _write_jsonl(args.out, out_rows)
    print(json.dumps(stats))
    return 0


def _consistency_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description="Score parent and variant outputs with grounded checks."
    )
    parser.add_argument("--parents", required=True, help="parent outputs jsonl")
    parser.add_argument("--variants", required=True, help="variant outputs jsonl")
    parser.add_argument(
        "--rows", "--parent-rows", dest="rows", default=None,
        help="parent rows jsonl (needed to score outputs)",
    )
    parser.add_argument(
        "--variant-rows", "--variants-rows", dest="variant_rows", default=None,
        help="variant rows jsonl (needed to score outputs)",
    )
    parser.add_argument(
        "--style",
        choices=["strict", "grounded"],
        default="grounded",
    )
    return parser


def _consistency_main(argv: list[str]) -> int:
    parser = _consistency_parser()
    args = parser.parse_args(argv)
    parent_records = _read_jsonl(args.parents)
    variant_records = _read_jsonl(args.variants)

    parent_rows = (
        _read_jsonl(args.rows) if args.rows else _records_rows(parent_records)
    )
    variant_rows = (
        _read_jsonl(args.variant_rows)
        if args.variant_rows
        else _records_rows(variant_records)
    )
    if not parent_rows:
        parser.error("parent rows missing: pass --rows with the parent rows file")
    if not variant_rows:
        parser.error(
            "variant rows missing: pass --variant-rows with the variant rows file"
        )

    report = consistency(
        parent_rows,
        variant_rows,
        _records_outputs(parent_records),
        _records_outputs(variant_records),
        args.style,
    )
    print(json.dumps(report))
    return 0


def main(argv: list[str] | None = None) -> int:
    argv = list(sys.argv[1:] if argv is None else argv)
    if argv and argv[0] == "consistency":
        return _consistency_main(argv[1:])
    if argv and argv[0] == "build":
        argv = argv[1:]
    return _build_main(argv)


if __name__ == "__main__":
    raise SystemExit(main())
