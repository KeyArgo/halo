import json
import os
import subprocess
import sys
from pathlib import Path

from entry.colorado_data.check import check_row, normalize, parse_passages, quoted_spans
from entry.colorado_data.hard_twins import build, dry_run_flip
from entry.colorado_data.items import GROUNDED_SYSTEM_PROMPT, REFUSAL, render_user

ROOT = Path(__file__).resolve().parents[3]

CASE_A = "900 P.3d 100"
CASE_B = "900 P.3d 101"
CASE_C = "900 P.3d 102"
CASE_D = "900 P.3d 103"

A1 = (
    "A landlord must return a tenant security deposit within one month after "
    "the tenant moves out. The landlord may keep part of the deposit only for "
    "unpaid rent or damage beyond ordinary wear and tear."
)
A2 = (
    "The tenant should send the landlord a written forwarding address after "
    "leaving the unit. Without an address the landlord may have trouble "
    "returning the deposit promptly."
)
A3 = (
    "A landlord who wrongfully keeps a deposit may be liable for twice the "
    "amount withheld by the landlord. The tenant must usually file a claim "
    "within the time allowed by law."
)
B1 = (
    "A landlord must give a tenant written notice before filing an eviction "
    "case in court. The notice must state the reason and the time the tenant "
    "has to respond."
)
C1 = (
    "A person may request public records from a Colorado government agency in "
    "writing. The request should describe the records clearly enough for the "
    "agency to find them."
)
D1 = (
    "A Colorado employer must pay a former employee all wages due on the next "
    "regular payday. The employer may not wait for the employee to ask for the "
    "money."
)

QUOTE = "must return a tenant security deposit within one month"
ANSWER = f'The passage states "{QUOTE}" [2]. Keep your receipts.'
QUESTION = "When must a landlord return a security deposit?"


def passage(passage_id, case_id, text, section="majority"):
    return {
        "passage_id": passage_id,
        "case_id": case_id,
        "case_title": f"Case {case_id}",
        "date": "2024-01-01",
        "section": section,
        "text": text,
    }


def all_passages():
    return [
        passage("a1", CASE_A, A1),
        passage("a2", CASE_A, A2),
        passage("a3", CASE_A, A3),
        passage("b1", CASE_B, B1),
        passage("c1", CASE_C, C1),
        passage("d1", CASE_D, D1),
    ]


def parent_rows():
    order = [all_passages()[3], all_passages()[0], all_passages()[4], all_passages()[5]]
    return [
        {
            "messages": [
                {"role": "system", "content": GROUNDED_SYSTEM_PROMPT},
                {"role": "user", "content": render_user(QUESTION, order)},
                {"role": "assistant", "content": ANSWER},
            ],
            "meta": {
                "item_id": "parent-1",
                "case_id": CASE_A,
                "split": "test",
                "gold_index": 2,
                "kind": "answer",
                "seed": "security deposit",
                "style": "grounded",
            },
        }
    ]


class FakeClient:
    def __init__(self, remove=None, flip=None, answers=False):
        self.remove = remove
        self.flip = flip
        self.answers = answers
        self.calls = []

    def complete(self, messages):
        user = messages[-1]["content"]
        self.calls.append(user)
        if '"answers"' in user:
            return json.dumps({"answers": self.answers})
        if '"changed_from"' in user:
            return json.dumps(self.flip)
        if '"edited"' in user:
            return json.dumps({"edited": self.remove})
        raise AssertionError(f"unexpected teacher prompt: {user[:120]}")


def valid_client():
    return FakeClient(
        remove=A1.replace(QUOTE, "this detail"),
        flip={
            "edited": A1.replace("one month", "two months"),
            "changed_from": "one month",
            "changed_to": "two months",
        },
    )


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


def by_variant(rows, name):
    return [row for row in rows if row["meta"]["variant"] == name]


def test_same_case_picks_same_case_neighbour_never_gold():
    output, stats = build(parent_rows(), all_passages(), client=valid_client())
    variant = by_variant(output, "same_case")
    assert len(variant) == 1
    row = variant[0]

    parsed = parse_passages(row["messages"][1]["content"])
    gold = parsed[1]["text"]
    assert gold == A2
    assert gold != A1
    case_of = {item["text"]: item["case_id"] for item in all_passages()}
    assert case_of[gold] == CASE_A

    parent = parse_passages(parent_rows()[0]["messages"][1]["content"])
    for index in (0, 2, 3):
        assert parsed[index]["text"] == parent[index]["text"]
    assert stats["variants"]["same_case"] == 1


def test_minimal_edit_remove_drops_quoted_spans_and_passes_check():
    output, _ = build(parent_rows(), all_passages(), client=valid_client())
    variant = by_variant(output, "minimal_edit_remove")
    assert len(variant) == 1
    row = variant[0]

    gold = parse_passages(row["messages"][1]["content"])[1]["text"]
    for span in quoted_spans(ANSWER):
        assert normalize(span).lower() not in normalize(gold).lower()

    assert row["meta"]["kind"] == "refusal"
    assert row["messages"][2]["content"] == REFUSAL
    assert check_row(row, REFUSAL, style="grounded")["verdict"] == "PASS"


def test_remove_verification_rejects_a_kept_quote():
    client = valid_client()
    client.remove = A1
    output, stats = build(parent_rows(), all_passages(), client=client)
    assert not by_variant(output, "minimal_edit_remove")
    assert stats["skipped"]["minimal_edit_remove:quote_kept"] == 1


def test_flip_variant_verification_and_empty_placeholder():
    output, _ = build(parent_rows(), all_passages(), client=valid_client())
    variant = by_variant(output, "minimal_edit_flip")
    assert len(variant) == 1
    row = variant[0]

    gold = parse_passages(row["messages"][1]["content"])[1]["text"]
    assert "two months" in gold
    assert "one month" not in gold
    assert row["messages"][2]["content"] == ""
    assert row["meta"]["kind"] == "answer"
    assert row["meta"]["gold_index"] == 2


def test_flip_verification_rejects_an_unchanged_passage():
    client = valid_client()
    client.flip = {
        "edited": A1,
        "changed_from": "one month",
        "changed_to": "two months",
    }
    output, stats = build(parent_rows(), all_passages(), client=client)
    assert not by_variant(output, "minimal_edit_flip")
    assert stats["skipped"]["minimal_edit_flip:changed_to_missing"] == 1


def test_row_format_matches_items_and_refusals_pass_grounded_check():
    output, _ = build(parent_rows(), all_passages(), client=valid_client())
    assert len(output) == 3
    for row in output:
        assert [message["role"] for message in row["messages"]] == [
            "system",
            "user",
            "assistant",
        ]
        assert row["messages"][0]["content"] == GROUNDED_SYSTEM_PROMPT
        meta = row["meta"]
        assert meta["parent_id"] == "parent-1"
        assert meta["item_id"] == f"parent-1-{meta['variant']}"
        assert meta["variant"] in {
            "same_case",
            "minimal_edit_remove",
            "minimal_edit_flip",
        }
    for row in output:
        if row["meta"]["kind"] == "refusal":
            assert check_row(row, REFUSAL, style="grounded")["verdict"] == "PASS"


def test_cli_dry_run_writes_all_variants(tmp_path):
    passages_path = tmp_path / "passages.jsonl"
    rows_path = tmp_path / "rows.jsonl"
    out_path = tmp_path / "twins.jsonl"
    passages_path.write_text(
        "".join(json.dumps(item) + "\n" for item in all_passages()),
        encoding="utf-8",
    )
    rows_path.write_text(
        "".join(json.dumps(item) + "\n" for item in parent_rows()),
        encoding="utf-8",
    )

    result = run_module(
        "entry.colorado_data.hard_twins",
        [
            "--rows",
            str(rows_path),
            "--passages",
            str(passages_path),
            "--out",
            str(out_path),
            "--dry-run",
        ],
    )
    assert result.returncode == 0, result.stderr
    stats = json.loads(result.stdout.strip().splitlines()[-1])
    assert stats["variants"] == {
        "same_case": 1,
        "minimal_edit_remove": 1,
        "minimal_edit_flip": 1,
    }

    produced = read_jsonl(out_path)
    assert len(produced) == 3
    assert {row["meta"]["variant"] for row in produced} == {
        "same_case",
        "minimal_edit_remove",
        "minimal_edit_flip",
    }
    for row in produced:
        if row["meta"]["kind"] == "refusal":
            assert check_row(row, REFUSAL, style="grounded")["verdict"] == "PASS"


def test_dry_run_flip_changes_a_number_or_yes_no_word():
    changed = dry_run_flip(A1)
    assert changed["changed_to"] in changed["edited"]
    assert changed["changed_from"] not in changed["edited"]
    numbered = dry_run_flip("The tenant has 14 days to respond to the notice.")
    assert numbered["changed_from"] == "14"
    assert numbered["changed_to"] == "15"
    assert "15" in numbered["edited"]
    assert "14" not in numbered["edited"]
