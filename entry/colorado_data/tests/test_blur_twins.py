"""Tests for the key-fact-blurred refusal twin builder."""

from __future__ import annotations

import json
from pathlib import Path

from entry.colorado_data.blur_twins import build_twins, main
from entry.colorado_data.check import normalize, parse_passages
from entry.colorado_data.items import REFUSAL, render_user

QUESTION = "Within how many days must a landlord return a security deposit?"

OTHER_A = (
    "The court also discussed ordinary wear and tear in a separate appeal "
    "and affirmed the judgment below."
)
OTHER_B = (
    "A tenant should keep receipts and photographs when leaving a rented "
    "unit."
)


def _passage(title: str, date: str, text: str) -> dict:
    return {"case_title": title, "date": date, "text": text}


def _gold_text(days: int) -> str:
    return (
        "A landlord must return a tenant security deposit within "
        f"{days} days after the tenant moves out and provides a forwarding "
        "address."
    )


def _answer_row(item_id: str, days: int) -> dict:
    passages = [
        _passage("Landlord v. Tenant", "2024-01-01", _gold_text(days)),
        _passage("Other v. Case", "2023-01-01", OTHER_A),
        _passage("Third v. Case", "2022-01-01", OTHER_B),
    ]
    answer = (
        'The passage states "must return a tenant security deposit within '
        f'{days} days" [1].'
    )
    return {
        "messages": [
            {"role": "system", "content": "Answer from the passages."},
            {"role": "user", "content": render_user(QUESTION, passages)},
            {"role": "assistant", "content": answer},
        ],
        "meta": {
            "item_id": item_id,
            "case_id": "Landlord v. Tenant",
            "split": "train",
            "gold_index": 1,
            "kind": "answer",
            "seed": "security deposit",
            "style": "grounded",
        },
    }


class _FixedClient:
    def __init__(self, passages: list[str]) -> None:
        self._passages = list(passages)
        self.calls: list[str] = []

    def complete(self, messages: list[dict[str, str]]) -> str:
        self.calls.append(messages[-1]["content"])
        return json.dumps({"passage": self._passages.pop(0)})


def _user(row: dict) -> str:
    return row["messages"][1]["content"]


def test_dry_run_twin_blurs_only_the_gold_passage():
    row = _answer_row("item-1", 30)
    twins, summary = build_twins(
        [row], n=1, seed=1, workers=1, dry_run=True
    )

    assert summary["accepted"] == 1
    assert summary["tried"] == 1
    twin = twins[0]
    original_user = _user(row)
    twin_user = _user(twin)

    assert twin_user.split("Passages:")[0] == original_user.split("Passages:")[0]
    original = parse_passages(original_user)
    varied = parse_passages(twin_user)
    assert len(original) == len(varied) == 3
    for index, (before, after) in enumerate(
        zip(original, varied, strict=True)
    ):
        assert before["header"] == after["header"]
        if index == 0:
            assert before["text"] != after["text"]
        else:
            assert before["text"] == after["text"]

    quote = "must return a tenant security deposit within 30 days"
    assert normalize(quote) not in normalize(twin_user)


def test_twin_has_refusal_answer_and_meta_fields():
    row = _answer_row("item-7", 15)
    twins, _ = build_twins([row], n=1, seed=2, workers=1, dry_run=True)

    twin = twins[0]
    assert twin["messages"][2]["content"] == REFUSAL
    meta = twin["meta"]
    assert meta["kind"] == "refusal"
    assert meta["variant"] == "cf_blur"
    assert meta["parent_id"] == "item-7"
    assert meta["item_id"] == "item-7-cf_blur"
    assert meta["case_id"] == row["meta"]["case_id"]
    assert meta["split"] == row["meta"]["split"]
    assert meta["gold_index"] == row["meta"]["gold_index"]


def test_rejects_unchanged_passage():
    row = _answer_row("item-2", 20)
    gold = parse_passages(_user(row))[0]["text"]
    client = _FixedClient([gold])

    twins, summary = build_twins(
        [row], n=1, seed=1, workers=1, client=client, dry_run=False
    )

    assert twins == []
    assert summary["accepted"] == 0
    assert summary["rejected"] == {"unchanged": 1}


def test_rejects_new_number():
    row = _answer_row("item-3", 30)
    gold = parse_passages(_user(row))[0]["text"]
    edited = gold.replace(
        "30 days", "the period provided by law days"
    ) + " See 42."
    client = _FixedClient([edited])

    twins, summary = build_twins(
        [row], n=1, seed=1, workers=1, client=client, dry_run=False
    )

    assert twins == []
    assert summary["accepted"] == 0
    assert summary["rejected"] == {"new_number": 1}


def test_deterministic_order_with_workers():
    rows = [
        _answer_row(f"item-{days}", days)
        for days in (30, 12, 20, 15, 25, 10, 18, 22)
    ]
    serial, serial_summary = build_twins(
        rows, n=len(rows), seed=9, workers=1, dry_run=True
    )
    parallel, parallel_summary = build_twins(
        rows, n=len(rows), seed=9, workers=4, dry_run=True
    )

    assert serial_summary["accepted"] == len(rows)
    assert parallel_summary["accepted"] == len(rows)
    serial_ids = [twin["meta"]["item_id"] for twin in serial]
    parallel_ids = [twin["meta"]["item_id"] for twin in parallel]
    assert serial_ids == parallel_ids


def test_cli_dry_run_writes_rows_and_manifest(tmp_path: Path):
    rows = [_answer_row("item-a", 30), _answer_row("item-b", 15)]
    rows_path = tmp_path / "in.jsonl"
    rows_path.write_text(
        "".join(json.dumps(row) + "\n" for row in rows), encoding="utf-8"
    )
    out_path = tmp_path / "out.jsonl"

    code = main(
        [
            "--rows",
            str(rows_path),
            "--out",
            str(out_path),
            "--n",
            "2",
            "--seed",
            "3",
            "--workers",
            "2",
            "--dry-run",
        ]
    )

    assert code == 0
    written = [
        json.loads(line)
        for line in out_path.read_text(encoding="utf-8").splitlines()
        if line.strip()
    ]
    assert len(written) == 2
    manifest = json.loads(
        Path(str(out_path) + ".manifest.json").read_text(encoding="utf-8")
    )
    assert manifest["seed"] == 3
    assert manifest["n"] == 2
    assert len(manifest["input_sha256"]) == 64
    assert manifest["summary"]["accepted"] == 2
