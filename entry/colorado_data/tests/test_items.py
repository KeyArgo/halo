import json
import os
import subprocess
import sys
from pathlib import Path

from entry.colorado_data.check import check_row, parse_passages
from entry.colorado_data.items import REFUSAL

ROOT = Path(__file__).resolve().parents[3]
FIXTURE = Path(__file__).parent / "fixtures" / "passages.jsonl"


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


def test_dry_run_end_to_end(tmp_path):
    split_path = tmp_path / "split.json"
    split_result = run_module(
        "entry.colorado_data.split",
        ["--passages", str(FIXTURE), "--out", str(split_path)],
    )
    assert split_result.returncode == 0, split_result.stderr
    split_map = json.loads(split_path.read_text(encoding="utf-8"))
    assert "train" in split_map.values()
    assert "test" in split_map.values()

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
            "--out",
            str(rows_path),
            "--dry-run",
        ],
    )
    assert items_result.returncode == 0, items_result.stderr

    train_rows = read_jsonl(rows_path)
    test_rows = read_jsonl(tmp_path / "rows_test.jsonl")
    assert train_rows
    assert test_rows
    assert {row["meta"]["split"] for row in train_rows} == {"train"}
    assert {row["meta"]["split"] for row in test_rows} == {"test"}

    kinds = set()
    for row in train_rows + test_rows:
        assert [message["role"] for message in row["messages"]] == [
            "system",
            "user",
            "assistant",
        ]
        meta = row["meta"]
        assert set(meta) == {
            "item_id",
            "case_id",
            "split",
            "gold_index",
            "kind",
            "seed",
        }
        assert meta["split"] == split_map[meta["case_id"]]
        assert len(parse_passages(row["messages"][1]["content"])) == 4
        result = check_row(row, REFUSAL)
        assert result["verdict"] == "PASS", (row, result)
        kinds.add(meta["kind"])
        if meta["kind"] == "refusal":
            assert row["messages"][2]["content"] == REFUSAL

    assert kinds == {"answer", "refusal"}

    # No passage from a test-split case may appear in any training row, and
    # no training-case passage may appear in a test row.
    fixture_rows = read_jsonl(FIXTURE)
    text_split = {
        " ".join(row["text"].split()): split_map[row["case_id"]] for row in fixture_rows
    }
    for rows, expected in ((train_rows, "train"), (test_rows, "test")):
        for row in rows:
            for passage in parse_passages(row["messages"][1]["content"]):
                assert text_split[" ".join(passage["text"].split())] == expected


def test_refusal_twin_keeps_question_and_swaps_only_gold(tmp_path):
    import json
    import re

    from entry.colorado_data import items

    fixtures = __import__("pathlib").Path(__file__).parent / "fixtures"
    passages = fixtures / "passages.jsonl"
    rows = [json.loads(line) for line in passages.read_text().splitlines() if line.strip()]
    split = {row["case_id"]: "train" for row in rows}
    split_path = tmp_path / "split.json"
    split_path.write_text(json.dumps(split))
    out = tmp_path / "rows.jsonl"
    items.main(["--passages", str(passages), "--split", str(split_path), "--n", "4",
                "--dry-run", "--out", str(out)])
    produced = [json.loads(line) for line in out.read_text().splitlines()]
    kinds = [row["meta"]["kind"] for row in produced]
    assert "refusal" in kinds
    for answer, refusal in zip(produced, produced[1:]):
        if answer["meta"]["kind"] != "answer" or refusal["meta"]["kind"] != "refusal":
            continue
        gold = answer["meta"]["gold_index"]
        split_a = re.split(r"\n\[\d\] ", answer["messages"][1]["content"])
        split_r = re.split(r"\n\[\d\] ", refusal["messages"][1]["content"])
        assert split_a[0] == split_r[0]
        assert split_a[gold] != split_r[gold]
        assert all(split_a[k] == split_r[k] for k in range(1, len(split_a)) if k != gold)
