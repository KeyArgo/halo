"""Compute case-clustered bootstrap 95% CIs and answer-miss failure taxonomy.

Resamples whole cases (with replacement, B=5000) so correlated questions from
the same court opinion are never treated as independent observations.
"""

from __future__ import annotations

import argparse
import json
import random
import re
from collections import Counter
from pathlib import Path
from typing import Any

from .check import REFUSAL, check_answer, classify, parse_passages


def read_jsonl(path: Path) -> list[dict[str, Any]]:
    return [json.loads(l) for l in path.open(encoding="utf-8") if l.strip()]


def _pair_balanced(labels: list[str], kinds: list[str]) -> float:
    ans_n = sum(1 for k in kinds if k == "answer")
    ref_n = sum(1 for k in kinds if k == "refusal")
    ans_h = sum(1 for l, k in zip(labels, kinds) if k == "answer" and l == "answer_hit")
    ref_h = sum(1 for l, k in zip(labels, kinds) if k == "refusal" and l == "refusal_hit")
    a = ans_h / ans_n if ans_n else 0.0
    r = ref_h / ref_n if ref_n else 0.0
    return 0.5 * (a + r)


def case_clustered_delta_ci(
    rows: list[dict[str, Any]],
    labels_a: list[str],
    labels_b: list[str],
    n_boot: int = 5000,
    seed: int = 42,
) -> dict[str, float]:
    """Paired bootstrap 95% CI for (model_a - model_b) clustered by meta.case_id."""
    by_case: dict[str, list[int]] = {}
    kinds = [r["meta"]["kind"] for r in rows]
    for idx, r in enumerate(rows):
        by_case.setdefault(str(r["meta"]["case_id"]), []).append(idx)

    cases = sorted(by_case.keys())
    rng = random.Random(seed)
    obs_a = _pair_balanced(labels_a, kinds)
    obs_b = _pair_balanced(labels_b, kinds)
    obs_delta = obs_a - obs_b

    deltas: list[float] = []
    k = len(cases)
    for _ in range(n_boot):
        picked = [cases[rng.randrange(k)] for _ in range(k)]
        idxs = [i for c in picked for i in by_case[c]]
        sub_k = [kinds[i] for i in idxs]
        da = _pair_balanced([labels_a[i] for i in idxs], sub_k)
        db = _pair_balanced([labels_b[i] for i in idxs], sub_k)
        deltas.append(da - db)

    deltas.sort()
    lo = deltas[int(0.025 * n_boot)]
    hi = deltas[int(0.975 * n_boot)]
    return {
        "score_a_pct": round(obs_a * 100, 2),
        "score_b_pct": round(obs_b * 100, 2),
        "delta_pp": round(obs_delta * 100, 2),
        "ci95_lo_pp": round(lo * 100, 2),
        "ci95_hi_pp": round(hi * 100, 2),
        "n_cases": k,
        "n_boot": n_boot,
    }


def failure_taxonomy(
    rows: list[dict[str, Any]],
    outputs: dict[str, str],
) -> dict[str, Any]:
    """Classify every answerable miss into mutually exclusive primary buckets."""
    buckets: Counter[str] = Counter()
    total_ans = 0
    hits = 0
    for r in rows:
        if r["meta"]["kind"] != "answer":
            continue
        total_ans += 1
        iid = r["meta"]["item_id"]
        out = outputs.get(iid, "")
        lbl = classify(out, r, style="grounded")
        if lbl == "answer_hit":
            hits += 1
            continue
        if lbl == "false_refusal":
            buckets["false_refusal"] += 1
            continue
        if lbl == "distractor_cite":
            buckets["wrong_passage_cite"] += 1
            continue
        u = next(m["content"] for m in r["messages"] if m["role"] == "user")
        ps = parse_passages(u)
        res = check_answer(out, ps, "answer", REFUSAL, r["meta"].get("gold_index"), "grounded")
        reasons = res.get("reasons") or []
        joined = " | ".join(reasons)
        has_short = "shorter than" in joined
        has_not_found = "not found in passage" in joined
        has_wrong_cite = "not the answering passage" in joined
        if has_short and not has_not_found and not has_wrong_cite:
            buckets["short_quote_only (<6 words)"] += 1
        elif has_not_found and not has_short:
            buckets["verbatim_copy_slip"] += 1
        elif has_short and has_not_found:
            buckets["short_quote_and_copy_slip"] += 1
        elif has_wrong_cite:
            buckets["wrong_passage_cite"] += 1
        else:
            buckets["other_format"] += 1

    return {
        "n_answer": total_ans,
        "answer_hits": hits,
        "misses": total_ans - hits,
        "buckets": dict(buckets),
    }


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--rows", required=True)
    parser.add_argument("--model", action="append", required=True, help="name=outputs.jsonl")
    parser.add_argument("--compare", action="append", default=[], help="nameA:nameB")
    parser.add_argument("--taxonomy", action="append", default=[], help="model name to run failure taxonomy on")
    parser.add_argument("--out", help="Optional JSON output path")
    args = parser.parse_args(argv)

    rows = read_jsonl(Path(args.rows))
    out_maps: dict[str, dict[str, str]] = {}
    lbl_maps: dict[str, list[str]] = {}
    for spec in args.model:
        name, path = spec.split("=", 1)
        omap = {r["item_id"]: r["output"] for r in read_jsonl(Path(path))}
        out_maps[name] = omap
        lbl_maps[name] = [classify(omap.get(r["meta"]["item_id"], ""), r, style="grounded") for r in rows]

    report: dict[str, Any] = {"comparisons": {}, "taxonomies": {}}
    for comp in args.compare:
        a, b = comp.split(":", 1)
        report["comparisons"][f"{a}_vs_{b}"] = case_clustered_delta_ci(rows, lbl_maps[a], lbl_maps[b])
    for name in args.taxonomy:
        report["taxonomies"][name] = failure_taxonomy(rows, out_maps[name])

    text = json.dumps(report, indent=2)
    if args.out:
        Path(args.out).write_text(text + "\n", encoding="utf-8")
    print(text)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
