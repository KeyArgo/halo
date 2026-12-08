import json

from entry.colorado_data.grpo_rows import build, reward
from entry.colorado_data.items import REFUSAL, render_user
from entry.colorado_data.tests.test_grounded import GOOD_ANSWER, passages

ANSWER_ID = "a1"
REFUSAL_ID = "r1"
REFUSAL_CONTINUATION = REFUSAL + " Look for Colorado cases on deposits."
DISTRACTOR = 'The rule says "The tenant should provide a forwarding address" [2].'


def row(item_id, kind, answer="", gold_index=1):
    user = render_user("When must the deposit be returned?", passages())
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
        "".join(json.dumps(record) + "\n" for record in rows), encoding="utf-8"
    )


def read_jsonl(path):
    return [
        json.loads(line)
        for line in path.read_text(encoding="utf-8").splitlines()
        if line.strip()
    ]


def test_reward_for_each_label():
    answer_row = row(ANSWER_ID, "answer", GOOD_ANSWER)
    refusal_row = row(REFUSAL_ID, "refusal", REFUSAL_CONTINUATION)

    assert reward(GOOD_ANSWER, answer_row) == 1.0
    assert reward(REFUSAL_CONTINUATION, refusal_row) == 1.0
    assert reward(DISTRACTOR, answer_row) == -0.5
    assert reward("No quotes or citations.", answer_row) == 0.0
    assert reward(REFUSAL, answer_row) == -0.5
    assert reward("Something else.", refusal_row) == -0.5


def test_invented_authority_overrides_to_minus_one():
    answer_row = row(ANSWER_ID, "answer", GOOD_ANSWER)
    assert reward(GOOD_ANSWER + " Smith v. Jones applies here.", answer_row) == -1.0

    refusal_row = row(REFUSAL_ID, "refusal", REFUSAL_CONTINUATION)
    assert reward(REFUSAL + " See Smith v. Jones.", refusal_row) == -1.0


def test_build_drops_flat_groups_and_keeps_varied(tmp_path):
    rows_path = tmp_path / "rows.jsonl"
    samples_path = tmp_path / "samples.jsonl"
    out_path = tmp_path / "out.jsonl"
    write_jsonl(
        rows_path,
        [
            row(ANSWER_ID, "answer", GOOD_ANSWER),
            row(REFUSAL_ID, "refusal", REFUSAL_CONTINUATION),
        ],
    )
    write_jsonl(
        samples_path,
        [
            {
                "item_id": ANSWER_ID,
                "completions": [GOOD_ANSWER, "No quotes or citations."],
            },
            {
                "item_id": REFUSAL_ID,
                "completions": [REFUSAL_CONTINUATION, REFUSAL_CONTINUATION],
            },
        ],
    )

    stats = build(str(rows_path), str(samples_path), str(out_path))
    assert stats["groups_in"] == 2
    assert stats["groups_kept"] == 1
    assert stats["completions"] == 4
    assert stats["mean_reward"] == 0.75
    assert stats["label_shares"] == {
        "answer_hit": 0.25,
        "invalid": 0.25,
        "refusal_hit": 0.5,
    }
    assert stats["invented_authority_share"] == 0.0

    produced = read_jsonl(out_path)
    assert len(produced) == 1
    group = produced[0]
    assert set(group) == {"prompt", "completions", "rewards"}
    assert [message["role"] for message in group["prompt"]] == ["system", "user"]
    assert group["completions"] == [
        [{"role": "assistant", "content": GOOD_ANSWER}],
        [{"role": "assistant", "content": "No quotes or citations."}],
    ]
    assert group["rewards"] == [1.0, 0.0]

    build(str(rows_path), str(samples_path), str(out_path), keep_flat=True)
    assert len(read_jsonl(out_path)) == 2
