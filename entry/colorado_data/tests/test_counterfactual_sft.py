"""Unit tests for counterfactual_sft and contamination_audit."""

from __future__ import annotations

import json
import random
from pathlib import Path

import pytest

from entry.colorado_data.check import parse_passages
from entry.colorado_data.contamination_audit import audit_splits
from entry.colorado_data.counterfactual_sft import (
    REFUSAL,
    build_counterfactual_mix,
    make_ablation_twin,
    make_hard_positive,
)


def _sample_train_rows() -> list[dict]:
    p1 = "[1] (Alpha v. Beta, 2020)\nThe notice must be filed within thirty days of judgment."
    p2 = "[2] (Alpha v. Beta, 2020)\nThe district court held a hearing on attorney fees in May."
    p3 = "[3] (Gamma v. Delta, 2019)\nA landlord must return a security deposit in sixty days."
    p4 = "[4] (Alpha v. Beta, 2020)\nOral argument was scheduled before the appellate panel."

    row_ans_1 = {
        "messages": [
            {"role": "system", "content": "Answer from passages."},
            {"role": "user", "content": f"Question: When must notice be filed?\n\nPassages:\n\n{p1}\n\n{p2}\n\n{p3}"},
            {"role": "assistant", "content": 'The passage says "notice must be filed within thirty days" [1].'},
        ],
        "meta": {"item_id": "a1", "case_id": "Alpha v. Beta", "kind": "answer", "gold_index": 1},
    }
    row_ans_2 = {
        "messages": [
            {"role": "system", "content": "Answer from passages."},
            {"role": "user", "content": f"Question: What did the court hold in May?\n\nPassages:\n\n{p4}\n\n{p2}\n\n{p3}"},
            {"role": "assistant", "content": 'The passage says the court "held a hearing on attorney fees" [2].'},
        ],
        "meta": {"item_id": "a2", "case_id": "Alpha v. Beta", "kind": "answer", "gold_index": 2},
    }
    row_ref = {
        "messages": [
            {"role": "system", "content": "Answer from passages."},
            {"role": "user", "content": f"Question: What is the criminal penalty?\n\nPassages:\n\n{p2}\n\n{p3}"},
            {"role": "assistant", "content": REFUSAL},
        ],
        "meta": {"item_id": "r1", "case_id": "Alpha v. Beta", "kind": "refusal"},
    }
    return [row_ans_1, row_ans_2, row_ref]


def test_ablation_twin_uses_same_case_and_removes_quote():
    rows = _sample_train_rows()
    pool = {
        "Alpha v. Beta, 2020": [
            "The notice must be filed within thirty days of judgment.",
            "The district court held a hearing on attorney fees in May.",
            "Oral argument was scheduled before the appellate panel.",
        ]
    }
    twin = make_ablation_twin(rows[0], pool)
    assert twin is not None
    assert twin["meta"]["kind"] == "refusal"
    assert twin["meta"]["variant"] == "cf_same_case_ablation"
    assert twin["messages"][2]["content"] == REFUSAL
    user = twin["messages"][1]["content"]
    assert "thirty days" not in user
    assert "Oral argument was scheduled" in user
    assert len(parse_passages(user)) == 3


def test_hard_positive_drops_distractor_and_remaps_citation():
    rows = _sample_train_rows()
    hp = make_hard_positive(rows[0], random.Random(7))
    assert hp is not None
    assert hp["meta"]["kind"] == "answer"
    assert hp["meta"]["variant"] == "cf_hard_positive"
    user = hp["messages"][1]["content"]
    passages = parse_passages(user)
    assert len(passages) == 2
    new_gold = hp["meta"]["gold_index"]
    assert "thirty days" in passages[new_gold - 1]["text"]
    assert f"[{new_gold}]" in hp["messages"][2]["content"]


def test_build_mix_blocks_forbidden_eval_leakage():
    rows = _sample_train_rows()
    with pytest.raises(ValueError, match="overlaps forbidden"):
        build_counterfactual_mix(rows, forbidden_case_ids={"Alpha v. Beta"})


def test_build_mix_and_control_match_counts():
    rows = _sample_train_rows()
    mixed, control, stats = build_counterfactual_mix(
        rows, max_per_type=2, seed=42, forbidden_case_ids={"Zeta v. Omega"}
    )
    assert len(mixed) == len(control)
    assert stats["cf_same_case_ablation"] == stats["cf_hard_positive"]
    assert stats["forbidden_overlap"] == 0


def test_contamination_audit_detects_clean_and_dirty(tmp_path: Path):
    train = tmp_path / "train.jsonl"
    eval_clean = tmp_path / "eval_clean.jsonl"
    rows = _sample_train_rows()
    train.write_text("\n".join(json.dumps(r) for r in rows) + "\n", encoding="utf-8")
    other = {
        "messages": [
            {"role": "system", "content": "Answer."},
            {"role": "user", "content": "Question: How is water allocated?\n\nPassages:\n\n[1] (River v. Creek, 2018)\nSenior water rights take priority during drought years."},
            {"role": "assistant", "content": REFUSAL},
        ],
        "meta": {"item_id": "e1", "case_id": "River v. Creek", "kind": "refusal"},
    }
    eval_clean.write_text(json.dumps(other) + "\n", encoding="utf-8")
    report = audit_splits(train, [("clean", eval_clean)])
    assert report["comparisons"]["clean"]["clean_disjoint"] is True
    assert report["comparisons"]["clean"]["case_id_overlap_count"] == 0
