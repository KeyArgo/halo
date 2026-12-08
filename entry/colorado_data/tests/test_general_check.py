import json

import pytest

from entry.colorado_data.general_check import (
    build_rows,
    check_all_lowercase,
    check_contains_exactly_one_banana,
    check_ends_with_question_mark,
    check_exactly_3_bullets,
    check_exactly_one_sentence,
    check_max_10_words,
    check_no_commas,
    check_starts_with_because,
    check_two_word_title,
    check_uppercase_only,
    load_prompts,
    main,
    score_arithmetic,
    score_constraint,
    score_factual,
    score_item,
    summarize,
)


def test_factual_contains_answer():
    assert score_factual("The capital of France is Paris.", "Paris")
    assert not score_factual("The capital is London.", "Paris")
    # A token match, not a substring: 0 is not inside 10.
    assert not score_factual("10 degrees Celsius", "0")
    assert score_factual("It freezes at 0 degrees Celsius.", "0")


def test_arithmetic_matches_any_number():
    assert score_arithmetic("The answer is 43.", "43")
    assert score_arithmetic("1,024 tokens", "1024")
    assert not score_arithmetic("The answer is 44.", "43")
    assert not score_arithmetic("no number here", "12")


def test_each_constraint_passes_and_fails():
    cases = [
        (check_all_lowercase, "the sky is blue", "The sky is blue"),
        (
            check_exactly_3_bullets,
            "- one\n- two\n- three",
            "- one\n- two",
        ),
        (check_two_word_title, "Title: The Lighthouse", "A Lighthouse At Dawn"),
        (check_max_10_words, "one two three four five six seven", " ".join("word" * 11)),
        (check_starts_with_because, "Because the sky scatters light.", "The sky scatters light."),
        (check_no_commas, "Cats sleep a lot.", "Cats sleep, then wake."),
        (check_exactly_one_sentence, "Water keeps us alive.", "Water helps. It keeps us alive."),
        (check_ends_with_question_mark, "Is it raining?", "It is raining."),
        (
            check_contains_exactly_one_banana,
            "I ate a banana at breakfast.",
            "I ate a banana and another banana.",
        ),
        (check_uppercase_only, "THE PACIFIC OCEAN", "The Pacific Ocean"),
    ]
    for scorer, good, bad in cases:
        assert scorer(good), scorer.__name__
        assert not scorer(bad), scorer.__name__


def test_score_constraint_dispatches_and_rejects_unknown():
    assert score_constraint("- a\n- b\n- c", "exactly_3_bullets")
    with pytest.raises(ValueError):
        score_constraint("anything", "no_such_constraint")


def test_score_item_leaves_manual_kinds_unscored():
    assert score_item({"kind": "factual", "expect": "Paris"}, "Paris") is True
    assert score_item({"kind": "writing"}, "Some prose.") is None
    assert score_item({"kind": "summarize"}, "A summary.") is None
    assert score_item({"kind": "factual"}, "Paris") is None


def test_build_rows_matches_eval_modal_shape():
    items = [
        {"id": "factual-01", "prompt": "Capital of France?", "kind": "factual", "expect": "Paris"},
        {"id": "writing-01", "prompt": "Write a haiku.", "kind": "writing"},
    ]
    rows = build_rows(items)
    assert rows[0] == {
        "messages": [
            {"role": "system", "content": "You are a helpful assistant."},
            {"role": "user", "content": "Capital of France?"},
        ],
        "meta": {"item_id": "factual-01", "kind": "factual", "expect": "Paris"},
    }
    assert "expect" not in rows[1]["meta"]


def test_summarize_rates_by_kind():
    items = [
        {"id": "f1", "kind": "factual", "expect": "Paris"},
        {"id": "f2", "kind": "factual", "expect": "Mars"},
        {"id": "w1", "kind": "writing"},
    ]
    outputs = {"f1": "Paris", "f2": "Venus", "w1": "prose"}
    summary = summarize(items, outputs)
    assert summary["factual"] == {"n": 2, "pass": 1, "rate": 0.5}
    assert summary["writing"] == {"n": 1, "manual": True}


def test_load_prompts_reads_rows_written_by_make_rows(tmp_path):
    items = [
        {"id": "a", "prompt": "q?", "kind": "factual", "expect": "A"},
        {"id": "b", "prompt": "write", "kind": "writing"},
    ]
    rows_path = tmp_path / "rows.jsonl"
    rows_path.write_text(
        "".join(json.dumps(row) + "\n" for row in build_rows(items)), encoding="utf-8"
    )
    assert load_prompts(rows_path) == items


def test_cli_make_rows_and_score(tmp_path, capsys):
    prompts = tmp_path / "prompts.jsonl"
    prompts.write_text(
        "\n".join(
            [
                json.dumps({"id": "f1", "prompt": "Capital?", "kind": "factual", "expect": "Paris"}),
                json.dumps({"id": "c1", "prompt": "List three.", "kind": "constraint", "expect": "exactly_3_bullets"}),
                json.dumps({"id": "w1", "prompt": "Write a line.", "kind": "writing"}),
            ]
        )
        + "\n",
        encoding="utf-8",
    )
    rows_path = tmp_path / "rows.jsonl"
    assert main(["make-rows", "--prompts", str(prompts), "--out", str(rows_path)]) == 0
    capsys.readouterr()  # drop make-rows' "wrote N rows" line
    rows = [json.loads(line) for line in rows_path.read_text(encoding="utf-8").splitlines()]
    assert [row["meta"]["item_id"] for row in rows] == ["f1", "c1", "w1"]

    base = tmp_path / "base.jsonl"
    base.write_text(
        "\n".join(
            [
                json.dumps({"item_id": "f1", "output": "London"}),
                json.dumps({"item_id": "c1", "output": "- a\n- b"}),
                json.dumps({"item_id": "w1", "output": "A line of prose."}),
            ]
        )
        + "\n",
        encoding="utf-8",
    )
    trained = tmp_path / "trained.jsonl"
    trained.write_text(
        "\n".join(
            [
                json.dumps({"item_id": "f1", "output": "Paris"}),
                json.dumps({"item_id": "c1", "output": "- a\n- b\n- c"}),
                json.dumps({"item_id": "w1", "output": "Another line."}),
            ]
        )
        + "\n",
        encoding="utf-8",
    )

    assert main(
        [
            "score",
            "--prompts",
            str(prompts),
            "--outputs",
            str(base),
            "--outputs",
            str(trained),
        ]
    ) == 0
    result = json.loads(capsys.readouterr().out)
    assert result["files"]["base.jsonl"]["factual"]["rate"] == 0.0
    assert result["files"]["trained.jsonl"]["factual"]["rate"] == 1.0
    assert result["files"]["trained.jsonl"]["constraint"]["rate"] == 1.0
    assert result["files"]["base.jsonl"]["writing"] == {"n": 1, "manual": True}
    assert result["manual_review"][0]["outputs"]["trained.jsonl"] == "Another line."


def test_bundled_prompts_have_fifty_items_and_valid_expects():
    items = load_prompts(
        __import__("entry.colorado_data.general_check", fromlist=["DEFAULT_PROMPTS"]).DEFAULT_PROMPTS
    )
    assert len(items) == 50
    kinds = [item["kind"] for item in items]
    for kind in ("factual", "arithmetic", "constraint", "writing", "summarize"):
        assert kinds.count(kind) == 10
    for item in items:
        if item["kind"] in ("factual", "arithmetic", "constraint"):
            assert item.get("expect")
