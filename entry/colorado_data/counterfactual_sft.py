"""Build counterfactual minimal-pair SFT rows from training data only.

Creates two balanced counterfactual transforms from ``kind == "answer"`` training rows:
1. ``cf_same_case_ablation`` (refusal): replaces the supporting passage with a
   different passage from the exact same case header (closest in length, zero
   quoted-span overlap, low lexical overlap with quoted spans) and labels it as
   a refusal. Prevents topic/case-name shortcuts and length shortcuts.
2. ``cf_hard_positive`` (answer): drops one irrelevant passage (when >=3 passages)
   and shuffles passage order, remapping ``[k]`` citations in the assistant reply
   to the new 1-based position of the supporting passage.

Also optionally emits a compute-matched control dataset (exact same total row
count and answer/refusal balance) by deterministically upsampling original
training rows.
"""

from __future__ import annotations

import argparse
import copy
import json
import random
import re
from pathlib import Path
from typing import Any

from .check import normalize, parse_passages, quoted_spans

REFUSAL = "The provided passages do not answer this question."

_CITE_RE = re.compile(r"\[(\d+)\]")
_WORD_RE = re.compile(r"[a-z0-9]+")


def read_jsonl(path: Path) -> list[dict[str, Any]]:
    rows: list[dict[str, Any]] = []
    with path.open(encoding="utf-8") as fh:
        for line in fh:
            line = line.strip()
            if line:
                rows.append(json.loads(line))
    return rows


def write_jsonl(path: Path, rows: list[dict[str, Any]]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8") as fh:
        for row in rows:
            fh.write(json.dumps(row, ensure_ascii=False) + "\n")


def _msg(row: dict[str, Any], role: str) -> str:
    for m in row.get("messages") or []:
        if m.get("role") == role:
            return str(m.get("content") or "")
    return ""


def _question_of(user_text: str) -> str:
    pos = user_text.find("\n\nPassages:")
    if pos < 0:
        pos = user_text.find("Passages:")
    head = user_text[:pos].strip() if pos >= 0 else user_text.strip()
    if head.lower().startswith("question:"):
        head = head[len("question:") :].strip()
    return head


def _render_user_from_parsed(question: str, passages: list[dict[str, str]]) -> str:
    blocks = []
    for idx, p in enumerate(passages, start=1):
        blocks.append(f"[{idx}] ({p['header']})\n{p['text']}")
    return f"Question: {question}\n\nPassages:\n\n" + "\n\n".join(blocks)


def _token_set(text: str) -> set[str]:
    return set(_WORD_RE.findall(normalize(text).lower()))


def _span_overlap_ratio(spans: list[str], candidate_text: str) -> float:
    cand_norm = normalize(candidate_text).lower()
    cand_toks = _token_set(candidate_text)
    if not cand_toks:
        return 1.0
    max_ratio = 0.0
    for span in spans:
        s_norm = normalize(span).lower()
        if not s_norm:
            continue
        if s_norm in cand_norm:
            return 1.0
        s_toks = _token_set(span)
        if not s_toks:
            continue
        ratio = len(s_toks & cand_toks) / len(s_toks)
        if ratio > max_ratio:
            max_ratio = ratio
    return max_ratio


def _build_header_pool(rows: list[dict[str, Any]]) -> dict[str, list[str]]:
    by_header: dict[str, dict[str, str]] = {}
    for row in rows:
        for p in parse_passages(_msg(row, "user")):
            h = p["header"].strip()
            t = p["text"].strip()
            t_norm = normalize(t).lower()
            if h and t_norm:
                by_header.setdefault(h, {}).setdefault(t_norm, t)
    return {h: list(texts.values()) for h, texts in by_header.items()}


def _cited_indices(answer: str) -> set[int]:
    return {int(m.group(1)) for m in _CITE_RE.finditer(answer)}


def _remap_citations(answer: str, old_idx: int, new_idx: int) -> str:
    return _CITE_RE.sub(
        lambda m: f"[{new_idx}]" if int(m.group(1)) == old_idx else m.group(0),
        answer,
    )


def make_ablation_twin(
    row: dict[str, Any],
    header_pool: dict[str, list[str]],
    max_span_overlap: float = 0.45,
) -> dict[str, Any] | None:
    meta = row.get("meta") or {}
    if meta.get("kind") != "answer":
        return None
    user_text = _msg(row, "user")
    answer = _msg(row, "assistant")
    question = _question_of(user_text)
    passages = parse_passages(user_text)
    gold_index = meta.get("gold_index")
    if (
        not question
        or not passages
        or not isinstance(gold_index, int)
        or not (1 <= gold_index <= len(passages))
    ):
        return None

    slot = gold_index - 1
    gold = passages[slot]
    spans = [s for s in quoted_spans(answer) if normalize(s)]
    if not spans:
        return None

    present_norms = {normalize(p["text"]).lower() for p in passages}
    candidates = []
    for cand_text in header_pool.get(gold["header"].strip(), ()):
        if normalize(cand_text).lower() in present_norms:
            continue
        if _span_overlap_ratio(spans, cand_text) > max_span_overlap:
            continue
        len_diff = abs(len(cand_text) - len(gold["text"]))
        candidates.append((len_diff, cand_text))

    if not candidates:
        return None
    candidates.sort(key=lambda pair: pair[0])
    chosen_text = candidates[0][1]

    new_passages = [
        {"header": p["header"].strip(), "text": p["text"].strip()} for p in passages
    ]
    new_passages[slot] = {"header": gold["header"].strip(), "text": chosen_text}

    new_meta = dict(meta)
    parent_id = str(meta.get("item_id") or "")
    new_meta.update(
        {
            "item_id": f"{parent_id}-cf_ablate",
            "parent_id": parent_id,
            "kind": "refusal",
            "variant": "cf_same_case_ablation",
        }
    )
    return {
        "messages": [
            {"role": "system", "content": _msg(row, "system")},
            {"role": "user", "content": _render_user_from_parsed(question, new_passages)},
            {"role": "assistant", "content": REFUSAL},
        ],
        "meta": new_meta,
    }


def make_hard_positive(
    row: dict[str, Any],
    rng: random.Random,
) -> dict[str, Any] | None:
    meta = row.get("meta") or {}
    if meta.get("kind") != "answer":
        return None
    user_text = _msg(row, "user")
    answer = _msg(row, "assistant")
    question = _question_of(user_text)
    passages = parse_passages(user_text)
    gold_index = meta.get("gold_index")
    if (
        not question
        or len(passages) < 2
        or not isinstance(gold_index, int)
        or not (1 <= gold_index <= len(passages))
    ):
        return None

    # Only transform rows where the assistant exclusively cites the gold passage.
    cited = _cited_indices(answer)
    if cited != {gold_index}:
        return None

    indexed = [
        (idx == gold_index, {"header": p["header"].strip(), "text": p["text"].strip()})
        for idx, p in enumerate(passages, start=1)
    ]

    # Drop one irrelevant passage when >= 3 passages exist.
    if len(indexed) >= 3:
        non_gold_positions = [i for i, (is_gold, _) in enumerate(indexed) if not is_gold]
        drop_pos = rng.choice(non_gold_positions)
        indexed.pop(drop_pos)

    # Shuffle order (try to move gold to a different index if possible).
    rng.shuffle(indexed)
    new_gold_index = next(
        idx for idx, (is_gold, _) in enumerate(indexed, start=1) if is_gold
    )
    new_passages = [p for _, p in indexed]
    new_answer = _remap_citations(answer, gold_index, new_gold_index)

    new_meta = dict(meta)
    parent_id = str(meta.get("item_id") or "")
    new_meta.update(
        {
            "item_id": f"{parent_id}-cf_pos",
            "parent_id": parent_id,
            "gold_index": new_gold_index,
            "kind": "answer",
            "variant": "cf_hard_positive",
        }
    )
    return {
        "messages": [
            {"role": "system", "content": _msg(row, "system")},
            {"role": "user", "content": _render_user_from_parsed(question, new_passages)},
            {"role": "assistant", "content": new_answer},
        ],
        "meta": new_meta,
    }


def build_counterfactual_mix(
    train_rows: list[dict[str, Any]],
    max_per_type: int = 400,
    seed: int = 42,
    forbidden_case_ids: set[str] | None = None,
) -> tuple[list[dict[str, Any]], list[dict[str, Any]], dict[str, Any]]:
    """Return (cf_mixed_rows, control_rows, stats)."""
    forbidden = forbidden_case_ids or set()
    train_cases = {
        str((r.get("meta") or {}).get("case_id") or "") for r in train_rows
    } - {""}
    leak = sorted(train_cases & forbidden)
    if leak:
        raise ValueError(f"Training set overlaps forbidden eval cases: {leak[:5]}")

    rng = random.Random(seed)
    header_pool = _build_header_pool(train_rows)

    answer_rows = [r for r in train_rows if (r.get("meta") or {}).get("kind") == "answer"]
    refusal_rows = [r for r in train_rows if (r.get("meta") or {}).get("kind") == "refusal"]

    shuffled_answers = list(answer_rows)
    rng.shuffle(shuffled_answers)

    ablation_twins: list[dict[str, Any]] = []
    hard_positives: list[dict[str, Any]] = []

    for row in shuffled_answers:
        if len(ablation_twins) < max_per_type:
            twin = make_ablation_twin(row, header_pool)
            if twin is not None:
                ablation_twins.append(twin)
        if len(hard_positives) < max_per_type:
            pos = make_hard_positive(row, rng)
            if pos is not None:
                hard_positives.append(pos)
        if len(ablation_twins) >= max_per_type and len(hard_positives) >= max_per_type:
            break

    # Balance counterfactual additions 1:1 between ablated refusals and hard positives.
    n_each = min(len(ablation_twins), len(hard_positives))
    ablation_twins = ablation_twins[:n_each]
    hard_positives = hard_positives[:n_each]

    mixed_rows = list(train_rows) + ablation_twins + hard_positives
    rng.shuffle(mixed_rows)

    # Compute-matched control: upsample original train rows with exact same answer/refusal delta.
    ctrl_rng = random.Random(seed + 1000)
    extra_pos = [copy.deepcopy(ctrl_rng.choice(answer_rows)) for _ in range(n_each)]
    extra_ref = [copy.deepcopy(ctrl_rng.choice(refusal_rows)) for _ in range(n_each)]
    for i, r in enumerate(extra_pos):
        r["meta"] = dict(r.get("meta") or {}, item_id=f"{r['meta']['item_id']}-ctrl_pos_{i}", variant="control_upsample")
    for i, r in enumerate(extra_ref):
        r["meta"] = dict(r.get("meta") or {}, item_id=f"{r['meta']['item_id']}-ctrl_ref_{i}", variant="control_upsample")

    control_rows = list(train_rows) + extra_pos + extra_ref
    ctrl_rng.shuffle(control_rows)

    stats = {
        "orig_total": len(train_rows),
        "orig_answer": len(answer_rows),
        "orig_refusal": len(refusal_rows),
        "cf_same_case_ablation": len(ablation_twins),
        "cf_hard_positive": len(hard_positives),
        "mixed_total": len(mixed_rows),
        "control_total": len(control_rows),
        "cf_share": round((2 * n_each) / len(mixed_rows), 4) if mixed_rows else 0.0,
        "forbidden_case_ids_checked": len(forbidden),
        "forbidden_overlap": 0,
    }
    return mixed_rows, control_rows, stats


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--train", required=True, help="Original train.jsonl")
    parser.add_argument("--out", required=True, help="Output counterfactual-mixed JSONL")
    parser.add_argument("--control-out", help="Optional compute-matched control JSONL")
    parser.add_argument(
        "--forbidden-eval",
        action="append",
        default=[],
        help="Eval JSONL whose case_ids must never appear in train (repeatable)",
    )
    parser.add_argument("--max-per-type", type=int, default=400)
    parser.add_argument("--seed", type=int, default=42)
    args = parser.parse_args(argv)

    train_rows = read_jsonl(Path(args.train))
    forbidden: set[str] = set()
    for p in args.forbidden_eval:
        for r in read_jsonl(Path(p)):
            cid = str((r.get("meta") or {}).get("case_id") or "")
            if cid:
                forbidden.add(cid)

    mixed, control, stats = build_counterfactual_mix(
        train_rows,
        max_per_type=args.max_per_type,
        seed=args.seed,
        forbidden_case_ids=forbidden,
    )
    write_jsonl(Path(args.out), mixed)
    if args.control_out:
        write_jsonl(Path(args.control_out), control)
    print(json.dumps(stats, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
