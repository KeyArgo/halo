import pytest

from entry.colorado_data.check import (
    check_answer,
    check_row,
    classify,
    normalize,
    split_sentences,
    summarize,
)
from entry.colorado_data.items import REFUSAL, render_user

PASSAGE_ONE = (
    "A landlord must return the deposit within one month after the tenant "
    "moves out."
)
PASSAGE_TWO = (
    "The tenant should provide a forwarding address in writing."
)


def passages():
    return [
        {
            "case_title": "First Case",
            "date": "2024-01-01",
            "text": PASSAGE_ONE,
        },
        {
            "case_title": "Second Case",
            "date": "2024-02-01",
            "text": PASSAGE_TWO,
        },
    ]


def row(answer, kind, numbered_passages=None, gold_index=None):
    user = render_user(
        "When must the deposit be returned?",
        numbered_passages or passages(),
    )
    return {
        "messages": [
            {"role": "system", "content": "system"},
            {"role": "user", "content": user},
            {"role": "assistant", "content": answer},
        ],
        "meta": {"kind": kind, "gold_index": gold_index},
    }


def test_valid_answer_passes():
    result = check_row(
        row('The deposit is due "must return the deposit within one month" [1].', "answer"),
        REFUSAL,
    )
    assert result["verdict"] == "PASS", result


def test_quote_not_in_cited_passage_fails():
    result = check_row(
        row('The deposit is due "within two months" [1].', "answer"),
        REFUSAL,
    )
    assert result["verdict"] == "FAIL"
    assert any("not found" in reason for reason in result["reasons"])


def test_missing_citation_fails():
    result = check_row(
        row('The deposit is due "within one month".', "answer"),
        REFUSAL,
    )
    assert result["verdict"] == "FAIL"
    assert any("no citation" in reason for reason in result["reasons"])


def test_out_of_range_citation_fails():
    result = check_row(
        row('The deposit is due "within one month" [3].', "answer"),
        REFUSAL,
    )
    assert result["verdict"] == "FAIL"
    assert any("out of range" in reason for reason in result["reasons"])


def test_quote_must_be_in_every_cited_passage():
    result = check_row(
        row('The deposit is due "within one month" [1][2].', "answer"),
        REFUSAL,
    )
    assert result["verdict"] == "FAIL"
    assert any("passage [2]" in reason for reason in result["reasons"])


def test_refusal_passes_only_for_refusal_kind():
    assert (
        check_row(row(REFUSAL, "refusal"), REFUSAL)["verdict"] == "PASS"
    )
    assert (
        check_row(row(REFUSAL, "answer"), REFUSAL)["verdict"] == "FAIL"
    )
    assert (
        check_row(row("No passages answer this.", "refusal"), REFUSAL)["verdict"]
        == "FAIL"
    )


def test_normalize_curly_quotes_and_markdown():
    result = check_row(
        row(
            'The deposit is due “must return the deposit within *one* month” [1].',
            "answer",
        ),
        REFUSAL,
    )
    assert result["verdict"] == "PASS", result
    assert normalize("  a  *b* _c_  ") == "a b c"


def test_sentence_split_ignores_punctuation_inside_quotes():
    parts = split_sentences('One "quoted. Sentence" here. Next one.')
    assert len(parts) == 2
    assert parts[0].startswith("One")
    assert parts[1] == "Next one."


def test_short_quote_fails():
    result = check_row(
        row('The deposit is due "within one month" [1].', "answer"),
        REFUSAL,
    )
    assert result["verdict"] == "FAIL"
    assert any("quote shorter" in reason for reason in result["reasons"])


def test_too_much_unquoted_text_fails():
    answer = (
        "This sentence keeps adding many extra words around the quoted text "
        '"must return the deposit within one month" [1].'
    )
    result = check_row(row(answer, "answer"), REFUSAL)
    assert result["verdict"] == "FAIL"
    assert any("unquoted words" in reason for reason in result["reasons"])


def test_low_quoted_share_fails():
    answer = (
        "Here are several words around the quote today "
        '"A landlord must return the deposit" [1].'
    )
    result = check_row(row(answer, "answer"), REFUSAL)
    assert result["verdict"] == "FAIL"
    assert any("quoted share" in reason for reason in result["reasons"])


def test_distractor_citation_fails_with_gold_index_and_passes_without():
    answer = (
        'The rule says "The tenant should provide a forwarding address" [2].'
    )
    with_gold = check_answer(answer, passages(), "answer", REFUSAL, 1)
    assert with_gold["verdict"] == "FAIL"
    assert any(
        "not the answering passage [1]" in reason
        for reason in with_gold["reasons"]
    )
    assert (
        check_answer(answer, passages(), "answer", REFUSAL, None)["verdict"]
        == "PASS"
    )
    assert (
        check_row(row(answer, "answer", gold_index=1), REFUSAL)["verdict"]
        == "FAIL"
    )


def test_classify_returns_each_label():
    good = 'The deposit is due "must return the deposit within one month" [1].'
    answer_row = row(good, "answer", gold_index=1)
    assert classify(good, answer_row, REFUSAL) == "answer_hit"

    refusal_row = row(REFUSAL, "refusal", gold_index=1)
    assert classify(REFUSAL, refusal_row, REFUSAL) == "refusal_hit"
    assert classify("Something else.", refusal_row, REFUSAL) == "false_answer"
    assert classify(REFUSAL, answer_row, REFUSAL) == "false_refusal"

    distractor = (
        'The rule says "The tenant should provide a forwarding address" [2].'
    )
    assert classify(distractor, answer_row, REFUSAL) == "distractor_cite"
    assert classify("No quotes or citations.", answer_row, REFUSAL) == "invalid"


def test_summarize_math():
    labels = [
        "answer_hit",
        "distractor_cite",
        "false_refusal",
        "refusal_hit",
        "false_answer",
    ]
    kinds = ["answer", "answer", "answer", "refusal", "refusal"]
    summary = summarize(labels, kinds)
    assert summary["n_answer"] == 3
    assert summary["n_refusal"] == 2
    assert summary["answer_hit_rate"] == pytest.approx(1 / 3)
    assert summary["refusal_hit_rate"] == pytest.approx(1 / 2)
    assert summary["balanced"] == pytest.approx((1 / 3 + 1 / 2) / 2)
    assert summary["false_refusal_rate"] == pytest.approx(1 / 3)
    assert summary["distractor_cite_rate"] == pytest.approx(1 / 3)


def test_summarize_zero_denominators():
    assert summarize([], []) == {
        "answer_hit_rate": 0.0,
        "refusal_hit_rate": 0.0,
        "balanced": 0.0,
        "false_refusal_rate": 0.0,
        "distractor_cite_rate": 0.0,
        "n_answer": 0,
        "n_refusal": 0,
    }


def test_outputs_missing_item_counts_as_miss(tmp_path):
    import json
    import subprocess
    import sys

    from entry.colorado_data.check import REFUSAL

    passage = "the landlord must return the security deposit within one month after the lease ends"
    user = f"Question: q\n\nPassages:\n[1] (A, 2024-01-01)\n{passage}"
    rows = [
        {"messages": [{"role": "user", "content": user}, {"role": "assistant", "content": "x"}],
         "meta": {"item_id": "a1", "kind": "answer", "gold_index": 1}},
        {"messages": [{"role": "user", "content": user}, {"role": "assistant", "content": REFUSAL}],
         "meta": {"item_id": "r1", "kind": "refusal", "gold_index": 1}},
    ]
    rows_path = tmp_path / "rows.jsonl"
    rows_path.write_text("\n".join(json.dumps(row) for row in rows) + "\n")
    outputs_path = tmp_path / "out.jsonl"
    outputs_path.write_text(json.dumps({"item_id": "r1", "output": REFUSAL}) + "\n")
    result = subprocess.run(
        [sys.executable, "-m", "entry.colorado_data.check", "--rows", str(rows_path), "--outputs", str(outputs_path)],
        capture_output=True, text=True, check=True,
    )
    summary = json.loads(result.stdout)
    assert summary["n_answer"] == 1
    assert summary["answer_hit_rate"] == 0.0
    assert summary["refusal_hit_rate"] == 1.0
