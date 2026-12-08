from entry.colorado_data.check import normalize, parse_passages
from entry.colorado_data.items import GROUNDED_SYSTEM_PROMPT, render_user
from entry.colorado_data.metamorphic import build, consistency

CASE_A = "900 P.3d 100"
CASE_B = "900 P.3d 101"
CASE_C = "900 P.3d 102"
CASE_D = "900 P.3d 103"
CASE_E = "900 P.3d 104"
CASE_F = "900 P.3d 105"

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
E1 = (
    "A tenant may repair a serious habitability defect and deduct the cost "
    "from rent after giving the landlord written notice and a reasonable time "
    "to fix it."
)
F1 = (
    "A small claims court may hear a dispute about money owed only when the "
    "amount claimed is within the limit set by Colorado law."
)

QUOTE = "must return a tenant security deposit within one month"
ANSWER = f'The passage states "{QUOTE}" [2].'
QUESTION = "When must a landlord return a security deposit?"


def passage(passage_id, case_id, text):
    return {
        "passage_id": passage_id,
        "case_id": case_id,
        "case_title": f"Case {case_id}",
        "date": "2024-01-01",
        "section": "majority",
        "text": text,
    }


def all_passages():
    return [
        passage("a1", CASE_A, A1),
        passage("a2", CASE_A, A2),
        passage("b1", CASE_B, B1),
        passage("c1", CASE_C, C1),
        passage("d1", CASE_D, D1),
        passage("e1", CASE_E, E1),
        passage("f1", CASE_F, F1),
    ]


def row(passages, gold_index, item_id, kind="answer", case_id=CASE_A):
    answer = ANSWER if kind == "answer" else ""
    return {
        "messages": [
            {"role": "system", "content": GROUNDED_SYSTEM_PROMPT},
            {"role": "user", "content": render_user(QUESTION, passages)},
            {"role": "assistant", "content": answer},
        ],
        "meta": {
            "item_id": item_id,
            "case_id": case_id,
            "split": "test",
            "gold_index": gold_index,
            "kind": kind,
            "seed": "security deposit",
            "style": "grounded",
        },
    }


def parent_rows():
    source = {item["passage_id"]: item for item in all_passages()}
    order = [source["b1"], source["a1"], source["c1"], source["d1"]]
    return [row(order, 2, "parent-1")]


def other_rows():
    source = {item["passage_id"]: item for item in all_passages()}
    order = [source["e1"], source["a2"], source["f1"]]
    return [row(order, 1, "parent-2", case_id=CASE_E)]


def variant_rows(rows, name):
    return [item for item in rows if item["meta"]["variant"] == name]


def test_shuffle_keeps_gold_text_at_new_index():
    output, stats = build(parent_rows(), variants=["shuffle"], seed=0)
    assert stats["variants"]["shuffle"] == 1
    variant = variant_rows(output, "shuffle")[0]

    assert variant["meta"]["parent_id"] == "parent-1"
    assert variant["meta"]["kind"] == "answer"
    assert [message["role"] for message in variant["messages"]] == [
        "system",
        "user",
    ]

    parsed = parse_passages(variant["messages"][1]["content"])
    gold_index = variant["meta"]["gold_index"]
    assert parsed[gold_index - 1]["text"] == A1
    assert len(parsed) == 4
    original = parse_passages(parent_rows()[0]["messages"][1]["content"])
    assert [item["text"] for item in parsed] != [item["text"] for item in original]


def test_evidence_removal_flips_label_and_drops_gold():
    output, stats = build(parent_rows(), variants=["evidence_removal"], seed=0)
    assert stats["variants"]["evidence_removal"] == 1
    variant = variant_rows(output, "evidence_removal")[0]

    assert variant["meta"]["kind"] == "refusal"
    assert variant["meta"]["gold_index"] is None
    assert [message["role"] for message in variant["messages"]] == [
        "system",
        "user",
    ]
    parsed = parse_passages(variant["messages"][1]["content"])
    assert len(parsed) == 3
    assert A1 not in [item["text"] for item in parsed]


def test_flood_never_inserts_a_same_case_passage():
    output, _ = build(
        parent_rows() + other_rows(),
        variants=["distractor_flood"],
        seed=0,
    )
    flood = [
        item
        for item in variant_rows(output, "distractor_flood")
        if item["meta"]["parent_id"] == "parent-1"
    ]
    assert len(flood) == 1
    variant = flood[0]
    assert variant["meta"]["kind"] == "answer"

    parsed = parse_passages(variant["messages"][1]["content"])
    parent_texts = {
        normalize(item["text"])
        for item in parse_passages(parent_rows()[0]["messages"][1]["content"])
    }
    extras = [
        item for item in parsed if normalize(item["text"]) not in parent_texts
    ]
    assert extras
    assert len(extras) <= 4
    for extra in extras:
        assert not extra["header"].startswith(f"Case {CASE_A}")
    assert parsed[variant["meta"]["gold_index"] - 1]["text"] == A1


def test_same_seed_is_deterministic():
    rows = parent_rows() + other_rows()
    first, first_stats = build(rows, seed=7)
    second, second_stats = build(rows, seed=7)
    assert first == second
    assert first_stats == second_stats


def test_consistency_reports_variant_and_joint_rates():
    parent = parent_rows()[0]
    output, _ = build([parent], variants=["shuffle"], seed=0)
    variant = variant_rows(output, "shuffle")[0]
    gold_index = variant["meta"]["gold_index"]
    variant_output = f'The passage states "{QUOTE}" [{gold_index}].'

    report = consistency(
        [parent],
        [variant],
        {parent["meta"]["item_id"]: parent["messages"][2]["content"]},
        {variant["meta"]["item_id"]: variant_output},
    )
    entry = report["variants"]["shuffle"]
    assert entry["n"] == 1
    assert entry["hit_rate"] == 1.0
    assert entry["joint_rate"] == 1.0
    assert report["overall"]["joint_rate"] == 1.0
