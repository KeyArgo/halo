from entry.colorado_data.split import assign, case_bucket, load_excludes


def test_case_bucket_is_deterministic_and_in_range():
    first = case_bucket("123 P.3d 456")
    assert first == case_bucket("123 P.3d 456")
    assert 0.0 <= first < 1.0
    values = {case_bucket(f"case-{index}") for index in range(100)}
    assert len(values) > 90


def test_assign_uses_excludes_and_bucket():
    assert assign("case-a", {"case-a"}) == "excluded"

    test_id = next(
        f"case-{index}"
        for index in range(10000)
        if case_bucket(f"case-{index}") < 0.15
    )
    assert assign(test_id, set()) == "test"

    train_id = next(
        f"case-{index}"
        for index in range(10000)
        if case_bucket(f"case-{index}") >= 0.15
    )
    assert assign(train_id, set()) == "train"


def test_load_excludes_is_generous(tmp_path):
    jsonl = tmp_path / "exclude.jsonl"
    jsonl.write_text(
        "\n".join(
            [
                '{"case_id": "A", "other": 1}',
                '{"citation": ["B", ["C"]]}',
                '{"meta": {"gold": "D"}}',
                '{"holdout_edges": ["E", ["F"]]}',
                '{"unrelated": "G"}',
            ]
        ),
        encoding="utf-8",
    )
    txt = tmp_path / "exclude.txt"
    txt.write_text("# comment\nH\n\nI\n", encoding="utf-8")

    excluded = load_excludes([jsonl, txt])
    assert {"A", "B", "C", "D", "E", "F", "H", "I"} <= excluded
    assert "G" not in excluded
