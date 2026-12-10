"""Smoke tests: the NY OOD pack builds and its reference rows pass check.py."""

import pytest

from entry.colorado_data.check import check_row
from entry.colorado_data.ny_ood.build_ood_ny import (
    REFUSAL,
    SCENARIOS,
    RAW,
    _norm,
    build_rows,
)


@pytest.fixture(scope="module")
def rows():
    return build_rows()


def test_pack_shape(rows):
    assert len(rows) == 60
    assert len(SCENARIOS) == 30
    kinds = [r["meta"]["kind"] for r in rows]
    assert kinds.count("answer") == 30
    assert kinds.count("refusal") == 30
    variants = {}
    for r in rows:
        variants[r["meta"]["variant"]] = variants.get(r["meta"]["variant"], 0) + 1
    assert variants == {"ood_answer": 30, "ood_evidence_removed": 14,
                        "ood_same_jurisdiction": 16}
    gold = sorted(r["meta"]["gold_index"] for r in rows
                  if r["meta"]["kind"] == "answer")
    assert gold.count(1) == 9 and gold.count(2) == 11 and gold.count(3) == 10


def test_reference_rows_pass_grounded_check(rows):
    """Every reference answer/refusal must PASS check.py style='grounded'."""
    for row in rows:
        result = check_row(row, style="grounded")
        assert result["verdict"] == "PASS", (row["meta"]["item_id"],
                                             result["reasons"])


def test_paired_refusal_not_answerable(rows):
    """Each refusal twin must remove or replace the decisive fact."""
    by_id = {r["meta"]["item_id"]: r for r in rows}
    for sc in SCENARIOS:
        ref = by_id[f"{sc['id']}-ref"]
        assert ref["messages"][2]["content"] == REFUSAL
        passages = ref["messages"][1]["content"].split("Passages:")[1]
        assert sc["decisive"] not in passages, f"{sc['id']}-ref still answers"
        # the answer twin's gold passage does contain the decisive fact
        ans = by_id[f"{sc['id']}-ans"]
        assert sc["decisive"] in ans["messages"][1]["content"]


def test_passages_verbatim_from_raw_sources(rows):
    """Every passage in every item must be a verbatim span of a raw source
    (except the hand-ablated evidence_removed texts, which are deliberate
    minimal edits of a verbatim gold passage)."""
    import re

    corpus = "\n".join(_norm(p.read_text()) for p in sorted(RAW.glob("*.md")))
    ablated = {sc["ablated_text"] for sc in SCENARIOS
               if sc["refusal_type"] == "evidence_removed"}
    for row in rows:
        for header_and_text in re.findall(r"\[\d\] \([^)]*\)\n(.+?)(?=\n\n|\Z)",
                                          row["messages"][1]["content"],
                                          flags=re.S):
            text = header_and_text.strip()
            if text in ablated:
                continue
            assert text in corpus, f"non-verbatim passage: {text[:60]!r}"
