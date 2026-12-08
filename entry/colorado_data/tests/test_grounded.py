import json
import os
import subprocess
import sys
from pathlib import Path

from entry.colorado_data.check import (
    check_answer,
    check_row,
    classify,
    invented_authority,
)
from entry.colorado_data.items import GROUNDED_SYSTEM_PROMPT, REFUSAL, render_user

ROOT = Path(__file__).resolve().parents[3]
FIXTURE = Path(__file__).parent / "fixtures" / "passages.jsonl"

PASSAGE_ONE = (
    "A landlord must return the deposit within one month after the tenant "
    "moves out."
)
PASSAGE_TWO = (
    "The tenant should provide a forwarding address in writing."
)

GOOD_ANSWER = (
    "Here is what the passage says. The passage states "
    '"must return the deposit within one month" [1]. '
    "You can send a written request to your landlord."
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


def test_grounded_answer_with_explanation_and_next_step_passes():
    result = check_row(row(GOOD_ANSWER, "answer", gold_index=1), REFUSAL,
                       style="grounded")
    assert result["verdict"] == "PASS", result


def test_grounded_uncited_law_sentence_fails():
    answer = (
        'The passage states "must return the deposit within one month" [1]. '
        "The court held that tenants win."
    )
    result = check_row(row(answer, "answer", gold_index=1), REFUSAL,
                       style="grounded")
    assert result["verdict"] == "FAIL"
    assert any(
        "states the law without a quote and citation" in reason
        for reason in result["reasons"]
    )


def test_grounded_invented_case_name_fails():
    answer = (
        'The passage states "must return the deposit within one month" [1]. '
        "Smith v. Jones applies here."
    )
    result = check_row(row(answer, "answer", gold_index=1), REFUSAL,
                       style="grounded")
    assert result["verdict"] == "FAIL"
    assert any(
        "names an authority not in the passages: Smith v. Jones" in reason
        for reason in result["reasons"]
    )


def test_grounded_case_name_present_in_passage_passes():
    named = (
        "In Smith v. Jones the court explained that a landlord must return "
        "the deposit within one month after the tenant moves out."
    )
    named_passages = [
        {"case_title": "Named Case", "date": "2024-01-01", "text": named},
        passages()[1],
    ]
    answer = (
        "Smith v. Jones governs. The passage states "
        '"a landlord must return the deposit within one month" [1].'
    )
    result = check_row(
        row(answer, "answer", numbered_passages=named_passages, gold_index=1),
        REFUSAL,
        style="grounded",
    )
    assert result["verdict"] == "PASS", result


def test_grounded_uncited_quote_fails():
    answer = 'The passage says "must return the deposit within one month".'
    result = check_row(row(answer, "answer", gold_index=1), REFUSAL,
                       style="grounded")
    assert result["verdict"] == "FAIL"
    assert any("quote but no citation" in reason for reason in result["reasons"])


def test_grounded_refusal_continuation_rules():
    ok = REFUSAL + " Look for Colorado cases on deposits."
    assert check_row(row(ok, "refusal", gold_index=1), REFUSAL,
                     style="grounded")["verdict"] == "PASS"
    assert check_row(row(REFUSAL + " See [2].", "refusal", gold_index=1),
                     REFUSAL, style="grounded")["verdict"] == "FAIL"
    assert check_row(row(REFUSAL + ' The court said "no".', "refusal",
                         gold_index=1), REFUSAL,
                     style="grounded")["verdict"] == "FAIL"


def test_grounded_classify_labels():
    answer_row = row(GOOD_ANSWER, "answer", gold_index=1)
    assert classify(GOOD_ANSWER, answer_row, REFUSAL,
                    style="grounded") == "answer_hit"

    refusal_output = REFUSAL + " Look for Colorado cases on deposits."
    refusal_row = row(refusal_output, "refusal", gold_index=1)
    assert classify(refusal_output, refusal_row, REFUSAL,
                    style="grounded") == "refusal_hit"
    assert classify("Something else.", refusal_row, REFUSAL,
                    style="grounded") == "false_answer"
    assert classify(REFUSAL, answer_row, REFUSAL,
                    style="grounded") == "false_refusal"

    distractor = (
        'The rule says "The tenant should provide a forwarding address" [2].'
    )
    assert classify(distractor, answer_row, REFUSAL,
                    style="grounded") == "distractor_cite"
    assert classify("No quotes or citations.", answer_row, REFUSAL,
                    style="grounded") == "invalid"


def test_invented_authority_helper():
    assert invented_authority("Smith v. Jones rules.", passages()) == [
        "Smith v. Jones"
    ]
    assert invented_authority("123 P.3d 456 controls.", passages()) == [
        "123 P.3d 456"
    ]
    assert invented_authority("The passage says nothing.", passages()) == []
    assert check_answer(
        'The passage states "must return the deposit within one month" [1].',
        passages(),
        "answer",
        REFUSAL,
        1,
        "grounded",
    )["verdict"] == "PASS"


def run_module(name, args):
    env = dict(os.environ)
    env["PYTHONPATH"] = str(ROOT) + os.pathsep + env.get("PYTHONPATH", "")
    return subprocess.run(
        [sys.executable, "-m", name, *args],
        cwd=ROOT,
        env=env,
        capture_output=True,
        text=True,
    )


def read_jsonl(path):
    return [
        json.loads(line)
        for line in Path(path).read_text(encoding="utf-8").splitlines()
        if line.strip()
    ]


def test_items_grounded_dry_run_passes(tmp_path):
    split_path = tmp_path / "split.json"
    split_result = run_module(
        "entry.colorado_data.split",
        ["--passages", str(FIXTURE), "--out", str(split_path)],
    )
    assert split_result.returncode == 0, split_result.stderr

    rows_path = tmp_path / "rows.jsonl"
    items_result = run_module(
        "entry.colorado_data.items",
        [
            "--passages",
            str(FIXTURE),
            "--split",
            str(split_path),
            "--n",
            "20",
            "--refusal-ratio",
            "0.25",
            "--style",
            "grounded",
            "--out",
            str(rows_path),
            "--dry-run",
        ],
    )
    assert items_result.returncode == 0, items_result.stderr

    rows = read_jsonl(rows_path) + read_jsonl(tmp_path / "rows_test.jsonl")
    assert rows
    for produced in rows:
        assert produced["meta"]["style"] == "grounded"
        assert produced["messages"][0]["content"] == GROUNDED_SYSTEM_PROMPT
        result = check_row(produced, REFUSAL, style="grounded")
        assert result["verdict"] == "PASS", (produced, result)
