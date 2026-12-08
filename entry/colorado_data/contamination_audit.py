"""Audit train-vs-eval contamination, near-duplicates, and SHA-256 provenance.

Checks:
1. File provenance: SHA-256 digest, byte size, row count, kind breakdown, unique cases.
2. Exact meta.case_id overlap between train and every evaluation split.
3. Exact normalized question overlap between train and every evaluation split.
4. Exact normalized passage-text overlap and passage-header overlap between train and eval.
5. Near-duplicate check via 5-word shingles (questions) and 8-word shingles (passages)
   at configurable Jaccard threshold.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import re
from collections import Counter
from pathlib import Path
from typing import Any

from .check import normalize, parse_passages

_WORD_RE = re.compile(r"[a-z0-9]+")


def sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as fh:
        for chunk in iter(lambda: fh.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def read_jsonl(path: Path) -> list[dict[str, Any]]:
    rows: list[dict[str, Any]] = []
    with path.open(encoding="utf-8") as fh:
        for line in fh:
            line = line.strip()
            if line:
                rows.append(json.loads(line))
    return rows


def _user_content(row: dict[str, Any]) -> str:
    for msg in row.get("messages") or []:
        if msg.get("role") == "user":
            return str(msg.get("content") or "")
    return ""


def _question_of(row: dict[str, Any]) -> str:
    user = _user_content(row)
    pos = user.find("\n\nPassages:")
    if pos < 0:
        pos = user.find("Passages:")
    head = user[:pos].strip() if pos >= 0 else user.strip()
    if head.lower().startswith("question:"):
        head = head[len("question:") :].strip()
    return head


def _tokens(text: str) -> list[str]:
    return _WORD_RE.findall(normalize(text).lower())


def _shingles(text: str, n: int) -> set[tuple[str, ...]]:
    toks = _tokens(text)
    if len(toks) < n:
        return {tuple(toks)} if toks else set()
    return {tuple(toks[i : i + n]) for i in range(len(toks) - n + 1)}


def _extract_split_features(rows: list[dict[str, Any]]) -> dict[str, Any]:
    case_ids: set[str] = set()
    item_ids: set[str] = set()
    kinds: Counter[str] = Counter()
    variants: Counter[str] = Counter()
    questions: dict[str, list[str]] = {}
    passages: dict[str, list[str]] = {}
    headers: set[str] = set()

    for row in rows:
        meta = row.get("meta") or {}
        item_id = str(meta.get("item_id") or "")
        case_id = str(meta.get("case_id") or "")
        kind = str(meta.get("kind") or "unknown")
        variant = str(meta.get("variant") or "")
        if item_id:
            item_ids.add(item_id)
        if case_id:
            case_ids.add(case_id)
        kinds[kind] += 1
        if variant:
            variants[variant] += 1

        q_norm = normalize(_question_of(row)).lower()
        if q_norm:
            questions.setdefault(q_norm, []).append(item_id)

        for p in parse_passages(_user_content(row)):
            h_norm = normalize(p.get("header") or "").lower()
            t_norm = normalize(p.get("text") or "").lower()
            if h_norm:
                headers.add(h_norm)
            if t_norm:
                passages.setdefault(t_norm, []).append(item_id)

    return {
        "row_count": len(rows),
        "unique_item_ids": len(item_ids),
        "unique_case_ids": len(case_ids),
        "case_ids": case_ids,
        "kinds": dict(kinds),
        "variants": dict(variants),
        "questions": questions,
        "passages": passages,
        "headers": headers,
    }


def _near_duplicates(
    train_texts: list[str],
    eval_texts: list[str],
    shingle_n: int,
    threshold: float,
    max_examples: int = 10,
) -> dict[str, Any]:
    """Find eval texts with Jaccard >= threshold against any train text."""
    # Build inverted index from shingle -> train indices for fast exact Jaccard checks.
    inv: dict[tuple[str, ...], list[int]] = {}
    train_sets: list[set[tuple[str, ...]]] = []
    for idx, text in enumerate(train_texts):
        s = _shingles(text, shingle_n)
        train_sets.append(s)
        for sh in s:
            inv.setdefault(sh, []).append(idx)

    hits = 0
    examples: list[dict[str, Any]] = []
    for e_text in eval_texts:
        e_set = _shingles(e_text, shingle_n)
        if not e_set:
            continue
        counts: Counter[int] = Counter()
        for sh in e_set:
            for t_idx in inv.get(sh, ()):
                counts[t_idx] += 1
        best_sim = 0.0
        best_t_idx = -1
        for t_idx, inter in counts.items():
            union = len(e_set) + len(train_sets[t_idx]) - inter
            if union <= 0:
                continue
            sim = inter / union
            if sim > best_sim:
                best_sim = sim
                best_t_idx = t_idx
        if best_sim >= threshold and best_t_idx >= 0:
            hits += 1
            if len(examples) < max_examples:
                examples.append(
                    {
                        "jaccard": round(best_sim, 4),
                        "eval_excerpt": e_text[:140],
                        "train_excerpt": train_texts[best_t_idx][:140],
                    }
                )
    return {
        "eval_unique_checked": len(eval_texts),
        "near_dup_count": hits,
        "threshold": threshold,
        "shingle_n": shingle_n,
        "examples": examples,
    }


def audit_splits(
    train_path: Path,
    eval_specs: list[tuple[str, Path]],
    question_threshold: float = 0.6,
    passage_threshold: float = 0.5,
) -> dict[str, Any]:
    train_rows = read_jsonl(train_path)
    train_feat = _extract_split_features(train_rows)

    provenance: dict[str, Any] = {
        "train": {
            "path": str(train_path),
            "sha256": sha256_file(train_path),
            "bytes": train_path.stat().st_size,
            "rows": train_feat["row_count"],
            "unique_item_ids": train_feat["unique_item_ids"],
            "unique_case_ids": train_feat["unique_case_ids"],
            "kinds": train_feat["kinds"],
        }
    }

    comparisons: dict[str, Any] = {}
    train_q_list = list(train_feat["questions"].keys())
    train_p_list = list(train_feat["passages"].keys())

    for label, eval_path in eval_specs:
        eval_rows = read_jsonl(eval_path)
        eval_feat = _extract_split_features(eval_rows)

        provenance[label] = {
            "path": str(eval_path),
            "sha256": sha256_file(eval_path),
            "bytes": eval_path.stat().st_size,
            "rows": eval_feat["row_count"],
            "unique_item_ids": eval_feat["unique_item_ids"],
            "unique_case_ids": eval_feat["unique_case_ids"],
            "kinds": eval_feat["kinds"],
            "variants": eval_feat["variants"],
        }

        case_overlap = sorted(train_feat["case_ids"] & eval_feat["case_ids"])
        header_overlap = sorted(train_feat["headers"] & eval_feat["headers"])
        exact_q_overlap = sorted(
            set(train_feat["questions"].keys()) & set(eval_feat["questions"].keys())
        )
        exact_p_overlap = sorted(
            set(train_feat["passages"].keys()) & set(eval_feat["passages"].keys())
        )

        # Exclude exact matches from near-dup scan so counts are clearly separated
        eval_q_non_exact = [
            q for q in eval_feat["questions"].keys() if q not in train_feat["questions"]
        ]
        eval_p_non_exact = [
            p for p in eval_feat["passages"].keys() if p not in train_feat["passages"]
        ]

        q_near = _near_duplicates(
            train_q_list, eval_q_non_exact, shingle_n=5, threshold=question_threshold
        )
        p_near = _near_duplicates(
            train_p_list, eval_p_non_exact, shingle_n=8, threshold=passage_threshold
        )

        comparisons[label] = {
            "case_id_overlap_count": len(case_overlap),
            "case_id_overlap": case_overlap[:20],
            "passage_header_overlap_count": len(header_overlap),
            "passage_header_overlap": header_overlap[:20],
            "exact_question_overlap_count": len(exact_q_overlap),
            "exact_passage_overlap_count": len(exact_p_overlap),
            "near_dup_questions": q_near,
            "near_dup_passages": p_near,
            "clean_disjoint": (
                len(case_overlap) == 0
                and len(exact_q_overlap) == 0
                and len(exact_p_overlap) == 0
                and p_near["near_dup_count"] == 0
            ),
        }

    return {"provenance": provenance, "comparisons": comparisons}


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--train", required=True, help="Training JSONL path")
    parser.add_argument(
        "--eval",
        action="append",
        required=True,
        help="Evaluation split as label=path (repeatable)",
    )
    parser.add_argument("--out", help="Optional path to write JSON report")
    parser.add_argument("--question-threshold", type=float, default=0.6)
    parser.add_argument("--passage-threshold", type=float, default=0.5)
    args = parser.parse_args(argv)

    eval_specs: list[tuple[str, Path]] = []
    for spec in args.eval:
        if "=" not in spec:
            parser.error(f"--eval must be label=path, got: {spec!r}")
        label, raw_path = spec.split("=", 1)
        eval_specs.append((label.strip(), Path(raw_path.strip())))

    report = audit_splits(
        Path(args.train),
        eval_specs,
        question_threshold=args.question_threshold,
        passage_threshold=args.passage_threshold,
    )
    text = json.dumps(report, indent=2, ensure_ascii=False)
    if args.out:
        out_path = Path(args.out)
        out_path.parent.mkdir(parents=True, exist_ok=True)
        out_path.write_text(text + "\n", encoding="utf-8")
    print(text)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
