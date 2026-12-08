import json

import pytest

from entry.colorado_data import judge
from entry.colorado_data.items import REFUSAL, render_user

PASSAGES = [
    {
        "case_title": "First Case",
        "date": "2024-01-01",
        "text": "A landlord must return the deposit within one month.",
    },
    {
        "case_title": "Second Case",
        "date": "2024-02-01",
        "text": "The tenant should provide a forwarding address in writing.",
    },
]

GOOD = 'The passage states "must return the deposit within one month" [1].'


def make_row(item_id, kind, answer=GOOD, gold_index=1):
    user = render_user("When must the deposit be returned?", PASSAGES)
    return {
        "messages": [
            {"role": "system", "content": "system"},
            {"role": "user", "content": user},
            {"role": "assistant", "content": answer},
        ],
        "meta": {"item_id": item_id, "kind": kind, "gold_index": gold_index},
    }


def write_jsonl(path, rows):
    path.write_text(
        "".join(json.dumps(record) + "\n" for record in rows),
        encoding="utf-8",
    )


def judge_record(item_id, correct=1, responsive=1, unsupported=0):
    return {
        "id": item_id,
        "correct": correct,
        "responsive": responsive,
        "unsupported_claim": unsupported,
        "note": "ok",
    }


def test_parse_judgements_tolerates_code_fences():
    reply = (
        "```json\n"
        '[{"id": "a1", "correct": 1, "responsive": 1, '
        '"unsupported_claim": 0, "note": "supported"}]\n'
        "```"
    )
    assert judge.parse_judgements(reply) == [
        {
            "id": "a1",
            "correct": 1,
            "responsive": 1,
            "unsupported_claim": 0,
            "note": "supported",
        }
    ]


def test_parse_judgements_normalises_bits_and_note_length():
    reply = json.dumps(
        [
            {
                "id": "a1",
                "correct": "1",
                "responsive": True,
                "unsupported_claim": 0,
                "note": " ".join(f"w{i}" for i in range(20)),
            }
        ]
    )
    parsed = judge.parse_judgements(reply)[0]
    assert parsed["correct"] == 1
    assert parsed["responsive"] == 1
    assert parsed["unsupported_claim"] == 0
    assert len(parsed["note"].split()) == 15


def test_parse_judgements_rejects_non_array():
    with pytest.raises(ValueError):
        judge.parse_judgements('{"id": "a1"}')


def test_build_prompt_marks_answer_passage_and_refusal_none():
    answer_row = make_row("a1", "answer")
    refusal_row = make_row("r1", "refusal", answer=REFUSAL)
    items = [
        judge._build_item("a1", answer_row, {"output": GOOD}),
        judge._build_item("r1", refusal_row, {"output": REFUSAL}),
    ]
    prompt = judge.build_prompt(items)
    assert "ITEM a1" in prompt
    assert "ANSWER PASSAGE: 1" in prompt
    assert "ITEM r1" in prompt
    assert "ANSWER PASSAGE: none" in prompt
    assert GOOD in prompt
    assert REFUSAL in prompt
    assert "correct" in prompt
    assert "responsive" in prompt
    assert "unsupported_claim" in prompt
    assert judge._prompt_ids(prompt) == ["a1", "r1"]


def test_outputs_are_graded_in_batches(tmp_path):
    rows = [make_row(f"a{index}", "answer") for index in range(5)]
    outputs_path = tmp_path / "run.jsonl"
    write_jsonl(
        outputs_path,
        [{"item_id": row["meta"]["item_id"], "output": GOOD} for row in rows],
    )

    calls = []

    def backend(model, prompt):
        ids = judge._prompt_ids(prompt)
        calls.append(ids)
        return json.dumps([judge_record(item_id) for item_id in ids])

    summary = judge.judge_outputs(
        rows,
        outputs_path,
        tmp_path,
        "agy",
        "fake",
        batch=2,
        backend=backend,
    )
    assert [len(call) for call in calls] == [2, 2, 1]
    assert summary["n"] == 5
    cache = judge._read_jsonl(tmp_path / "run.agy.jsonl")
    assert {record["id"] for record in cache} == {f"a{index}" for index in range(5)}


def test_resume_skips_cached_ids(tmp_path):
    rows = [make_row(f"a{index}", "answer") for index in range(3)]
    outputs_path = tmp_path / "run.jsonl"
    write_jsonl(
        outputs_path,
        [{"item_id": row["meta"]["item_id"], "output": GOOD} for row in rows],
    )
    write_jsonl(
        tmp_path / "run.agy.jsonl",
        [judge_record("a0")],
    )

    calls = []

    def backend(model, prompt):
        ids = judge._prompt_ids(prompt)
        calls.extend(ids)
        return json.dumps([judge_record(item_id) for item_id in ids])

    summary = judge.judge_outputs(
        rows,
        outputs_path,
        tmp_path,
        "agy",
        "fake",
        batch=10,
        backend=backend,
    )
    assert calls == ["a1", "a2"]
    assert summary["n"] == 3
    assert summary["failures"] == []


def test_parse_failures_are_recorded(tmp_path):
    rows = [make_row("a1", "answer")]
    outputs_path = tmp_path / "run.jsonl"
    write_jsonl(outputs_path, [{"item_id": "a1", "output": GOOD}])

    calls = []

    def backend(model, prompt):
        calls.append(prompt)
        return "not json"

    summary = judge.judge_outputs(
        rows,
        outputs_path,
        tmp_path,
        "agy",
        "fake",
        batch=10,
        backend=backend,
    )
    assert len(calls) == 3
    assert summary["failures"] == ["a1"]
    assert summary["n"] == 0


def test_summary_math_and_check_agreement():
    rows = [
        make_row("a1", "answer"),
        make_row("a2", "answer"),
        make_row("r1", "refusal", answer=REFUSAL),
    ]
    items = [
        judge._build_item("a1", rows[0], {"output": GOOD}),
        judge._build_item("a2", rows[1], {"output": "No quotes."}),
        judge._build_item("r1", rows[2], {"output": REFUSAL}),
    ]
    results = {
        "a1": judge_record("a1"),
        "a2": judge_record("a2", correct=0, responsive=1, unsupported=1),
        "r1": judge_record("r1", correct=1, responsive=0, unsupported=0),
    }

    summary = judge.summarize(items, results)
    assert summary["n"] == 3
    assert summary["correct_rate"] == pytest.approx(2 / 3)
    assert summary["responsive_rate"] == pytest.approx(2 / 3)
    assert summary["unsupported_rate"] == pytest.approx(1 / 3)

    assert summary["by_kind"]["answer"]["n"] == 2
    assert summary["by_kind"]["answer"]["correct_rate"] == pytest.approx(0.5)
    assert summary["by_kind"]["answer"]["responsive_rate"] == pytest.approx(1.0)
    assert summary["by_kind"]["answer"]["unsupported_rate"] == pytest.approx(0.5)
    assert summary["by_kind"]["refusal"]["n"] == 1
    assert summary["by_kind"]["refusal"]["correct_rate"] == 1.0

    agreement = summary["check_agreement"]
    assert agreement["n"] == 3
    assert agreement["check_hit"] == 2
    assert agreement["check_miss"] == 1
    assert agreement["agree"] == 3
    assert agreement["rate"] == pytest.approx(1.0)
    assert agreement["judge_correct_check_hit"] == 2
    assert agreement["judge_wrong_check_miss"] == 1


def test_summary_zero_denominators():
    summary = judge.summarize([], {})
    assert summary["n"] == 0
    assert summary["correct_rate"] == 0.0
    assert summary["responsive_rate"] == 0.0
    assert summary["unsupported_rate"] == 0.0
    assert summary["by_kind"] == {}
    assert summary["check_agreement"]["rate"] == 0.0


def test_main_dry_run_writes_summary(tmp_path):
    rows = [make_row("a1", "answer")]
    rows_path = tmp_path / "rows.jsonl"
    write_jsonl(rows_path, rows)
    outputs_path = tmp_path / "base.jsonl"
    write_jsonl(outputs_path, [{"item_id": "a1", "output": GOOD}])

    code = judge.main(
        [
            "--rows",
            str(rows_path),
            "--outputs",
            str(outputs_path),
            "--out-dir",
            str(tmp_path / "out"),
            "--judge",
            "agy",
            "--model",
            "fake",
            "--batch",
            "10",
            "--dry-run",
        ]
    )
    assert code == 0
    assert (tmp_path / "out" / "base.agy.jsonl").exists()
