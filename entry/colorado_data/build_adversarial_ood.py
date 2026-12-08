"""Build 30 original synthetic adversarial OOD stress items.

Tests evaluator and model robustness against four adversarial failure modes
(15 answerable + 15 paired refusals):
1. Superseded / outdated rule trap embedded in a distractor passage.
2. Relevant-looking but nonresponsive passage (same topic, missing decisive fact).
3. Contradictory/scope-distinction rule trap (only one passage governs the asked category).
4. Citation-order / position swap across fictional municipal and agency rules.
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path
from typing import Any

SYSTEM_PROMPT = (
    "Answer helpfully from the passages. Explain in plain English and suggest practical next steps. "
    "Whenever you state what a court or the law says, quote the passage word for word in double quotes "
    "and cite it like [n]. Never name a case, statute or rule that is not in the passages. "
    "If the passages don't answer the question, start with: The provided passages do not answer this question. "
    "Then you may say what kind of source to look for, without naming any case or statute."
)

REFUSAL = "The provided passages do not answer this question."

SCENARIOS: list[dict[str, Any]] = [
    {
        "id": "adv-superseded-01",
        "category": "superseded_rule",
        "case_id": "Pinecrest Municipal Code § 4.10",
        "question": "Under the Pinecrest Municipal Code, how many days does a homeowner have to appeal a fence-height citation?",
        "gold_header": "Pinecrest Municipal Code § 4.10, Pinecrest",
        "gold_text": "Any property owner who receives a written fence-height citation may file a written administrative appeal with the zoning clerk within 18 calendar days of the mailing date.",
        "gold_answer": 'The code states that a homeowner "may file a written administrative appeal with the zoning clerk within 18 calendar days of the mailing date" [2]. Check the mailing date on your citation and submit your appeal in writing before day 18.',
        "distractors": [
            ("Pinecrest Municipal Code § 4.11 (Repealed 2012), Pinecrest", "Prior to 2012, fence-height appeals followed a repealed ninety-day review window. Standard fence permits require a site sketch before construction begins."),
            ("Pinecrest Municipal Code § 4.12, Pinecrest", "Corner-lot shrubs may not obstruct driver visibility within twenty feet of an intersection."),
        ],
        "ablated_text": "Any property owner who receives a written fence-height citation may file a written administrative appeal with the zoning clerk using the municipal portal.",
        "gold_pos": 2,
    },
    {
        "id": "adv-superseded-02",
        "category": "superseded_rule",
        "case_id": "Harborview Transit Reg. § 9.2",
        "question": "What is the refund fee for canceling an annual Harborview ferry pass within the first month?",
        "gold_header": "Harborview Transit Reg. § 9.2, Harborview",
        "gold_text": "Passengers who cancel an annual ferry pass within thirty days of purchase receive a prorated refund minus a flat twenty-five dollar administrative processing fee.",
        "gold_answer": 'Under the regulation, riders who cancel within thirty days "receive a prorated refund minus a flat twenty-five dollar administrative processing fee" [3]. Keep your purchase receipt when submitting the cancellation request.',
        "distractors": [
            ("Harborview Transit Reg. § 9.1 (Archived), Harborview", "Under an archived promotional pilot that ended in 2021, cancellation fees were waived. Monthly commuter passes are nontransferable between riders."),
            ("Harborview Transit Reg. § 9.4, Harborview", "Bicycles are permitted on the lower deck subject to space availability during peak crossings."),
        ],
        "ablated_text": "Passengers who cancel an annual ferry pass within thirty days of purchase receive a prorated refund subject to the authority's published fee schedule.",
        "gold_pos": 3,
    },
    {
        "id": "adv-superseded-03",
        "category": "superseded_rule",
        "case_id": "Meadowbrook HOA Rule 12(b)",
        "question": "How many days in advance must a Meadowbrook HOA board post notice of a special assessment vote?",
        "gold_header": "Meadowbrook HOA Rule 12(b), Meadowbrook",
        "gold_text": "The association board must post written notice of any special assessment vote at least 14 calendar days before the meeting on the community bulletin board and by email.",
        "gold_answer": 'The rule requires that "The association board must post written notice of any special assessment vote at least 14 calendar days before the meeting" [1]. Check both your email and the bulletin board timestamp to confirm timely notice.',
        "distractors": [
            ("Meadowbrook HOA Rule 12(c), Meadowbrook", "Emergency snow-removal notices may be posted 24 hours in advance. Regular monthly board meetings are open to all unit owners."),
            ("Meadowbrook HOA Rule 12(d), Meadowbrook", "Minutes from open board meetings must be archived by the association secretary."),
        ],
        "ablated_text": "The association board must post written notice of any special assessment vote before the meeting on the community bulletin board and by email.",
        "gold_pos": 1,
    },
    {
        "id": "adv-nonresp-01",
        "category": "nonresponsive_topic",
        "case_id": "Silverton Water District Policy § 3.4",
        "question": "What late-payment interest rate does the Silverton Water District charge on overdue commercial water bills?",
        "gold_header": "Silverton Water District Policy § 3.4, Silverton",
        "gold_text": "Commercial water accounts that remain unpaid more than forty-five days past the billing date accrue simple interest at 1.25 percent per month until paid in full.",
        "gold_answer": 'The policy states that overdue commercial accounts "accrue simple interest at 1.25 percent per month until paid in full" after forty-five days [2]. Review your billing date to see when interest starts running.',
        "distractors": [
            ("Silverton Water District Policy § 3.1, Silverton", "Residential customers may enroll in equalized monthly billing after twelve months of continuous service."),
            ("Silverton Water District Policy § 3.5, Silverton", "Water meters are inspected annually by district technicians for accuracy and leaks."),
        ],
        "ablated_text": "Commercial water accounts that remain unpaid past the billing date are subject to delinquency notices and collection procedures.",
        "gold_pos": 2,
    },
    {
        "id": "adv-nonresp-02",
        "category": "nonresponsive_topic",
        "case_id": "Oakridge Library Policy § 6.1",
        "question": "How many consecutive hours can a patron reserve a quiet study room at the Oakridge Public Library?",
        "gold_header": "Oakridge Library Policy § 6.1, Oakridge",
        "gold_text": "Cardholders may reserve a quiet study room for up to two consecutive hours per day, and reservations expire fifteen minutes after the scheduled start time if unclaimed.",
        "gold_answer": 'The policy provides that "Cardholders may reserve a quiet study room for up to two consecutive hours per day" [1]. Arrive within fifteen minutes of your slot so the booking does not expire.',
        "distractors": [
            ("Oakridge Library Policy § 6.2, Oakridge", "Covered beverages are permitted in the main reading hall, while hot food is restricted to the lobby."),
            ("Oakridge Library Policy § 6.3, Oakridge", "Study rooms are equipped with power outlets and dry-erase boards for group use."),
        ],
        "ablated_text": "Cardholders may reserve a quiet study room online or at the reference desk, and reservations expire fifteen minutes after the scheduled start time if unclaimed.",
        "gold_pos": 1,
    },
    {
        "id": "adv-nonresp-03",
        "category": "nonresponsive_topic",
        "case_id": "Cedarville Building Reg. § 11.7",
        "question": "How long is an approved residential deck permit valid in Cedarville before work must begin?",
        "gold_header": "Cedarville Building Reg. § 11.7, Cedarville",
        "gold_text": "An approved residential deck permit remains valid for 180 days from issuance and automatically lapses if construction has not commenced within that period.",
        "gold_answer": 'The regulation states that "An approved residential deck permit remains valid for 180 days from issuance" and lapses if work has not started [3]. Schedule your footing inspection before day 180.',
        "distractors": [
            ("Cedarville Building Reg. § 11.2, Cedarville", "Permit applicants must submit scaled elevation drawings showing joist spacing and ledger attachment."),
            ("Cedarville Building Reg. § 11.9, Cedarville", "Final inspections require unobstructed access to all structural fasteners beneath the deck."),
        ],
        "ablated_text": "An approved residential deck permit must be posted visibly at the job site throughout construction and inspection.",
        "gold_pos": 3,
    },
    {
        "id": "adv-contra-01",
        "category": "scope_distinction",
        "case_id": "Northstar Carrier Tariff § 8.3",
        "question": "What is the maximum baggage-loss liability for a domestic passenger on Northstar Rail?",
        "gold_header": "Northstar Carrier Tariff § 8.3, Northstar",
        "gold_text": "For domestic rail journeys, Northstar Rail limits checked baggage-loss liability to five hundred dollars per ticketed passenger unless excess value is declared in advance.",
        "gold_answer": 'For domestic trips, "Northstar Rail limits checked baggage-loss liability to five hundred dollars per ticketed passenger unless excess value is declared in advance" [2]. Declare higher value at check-in if you are carrying expensive gear.',
        "distractors": [
            ("Northstar Carrier Tariff § 8.4, Northstar", "For international cross-border rail journeys, checked baggage-loss liability is capped at one thousand two hundred dollars per passenger."),
            ("Northstar Carrier Tariff § 8.1, Northstar", "Each ticketed passenger may check two standard suitcases weighing no more than fifty pounds each."),
        ],
        "ablated_text": "For domestic rail journeys, passengers must report missing checked baggage at the destination station counter before leaving the terminal.",
        "gold_pos": 2,
    },
    {
        "id": "adv-contra-02",
        "category": "scope_distinction",
        "case_id": "Alder Creek Park Rule § 2.8",
        "question": "During winter months, what time does the main vehicle gate at Alder Creek Park close?",
        "gold_header": "Alder Creek Park Rule § 2.8, Alder Creek",
        "gold_text": "From November through March, the main vehicle gate at Alder Creek Park closes promptly at 6:00 p.m., and vehicles left inside after closing may be towed.",
        "gold_answer": 'During winter, "From November through March, the main vehicle gate at Alder Creek Park closes promptly at 6:00 p.m." [1]. Plan your exit ahead of 6:00 p.m. so your car is not locked in or towed.',
        "distractors": [
            ("Alder Creek Park Rule § 2.7, Alder Creek", "From April through October, the main vehicle gate at Alder Creek Park remains open until 9:30 p.m. daily."),
            ("Alder Creek Park Rule § 2.9, Alder Creek", "Dogs must remain on a leash no longer than six feet on all paved park trails."),
        ],
        "ablated_text": "From November through March, winter trailhead maintenance may temporarily close interior parking loops during heavy snow.",
        "gold_pos": 1,
    },
    {
        "id": "adv-contra-03",
        "category": "scope_distinction",
        "case_id": "Redwood Co-op Bylaws § 5.5",
        "question": "How many votes are required to amend the Redwood Co-op bylaws?",
        "gold_header": "Redwood Co-op Bylaws § 5.5, Redwood",
        "gold_text": "Any amendment to these bylaws requires approval by at least two-thirds of the voting members present at a duly noticed annual or special meeting.",
        "gold_answer": 'The bylaws state that "Any amendment to these bylaws requires approval by at least two-thirds of the voting members present at a duly noticed annual or special meeting" [3]. Verify quorum and notice requirements before calling the vote.',
        "distractors": [
            ("Redwood Co-op Bylaws § 5.2, Redwood", "Routine operating budgets and committee appointments are approved by a simple majority of voting members present."),
            ("Redwood Co-op Bylaws § 5.1, Redwood", "Each active household membership carries exactly one vote at member meetings."),
        ],
        "ablated_text": "Proposed amendments to these bylaws must be circulated to all active members in writing prior to the annual or special meeting.",
        "gold_pos": 3,
    },
    {
        "id": "adv-deadline-01",
        "category": "deadline_ablation",
        "case_id": "Westgate Procurement Rule § 7.2",
        "question": "Within how many business days after a bid award must a vendor file a bid protest with Westgate County?",
        "gold_header": "Westgate Procurement Rule § 7.2, Westgate",
        "gold_text": "An unsuccessful bidder must submit a written bid protest to the purchasing director within five business days after public posting of the notice of intent to award.",
        "gold_answer": 'Under the rule, "An unsuccessful bidder must submit a written bid protest to the purchasing director within five business days after public posting of the notice of intent to award" [2]. Check the posting timestamp and file before the fifth business day closes.',
        "distractors": [
            ("Westgate Procurement Rule § 7.1, Westgate", "Sealed bids are opened publicly in the county administration auditorium at the time listed in the solicitation."),
            ("Westgate Procurement Rule § 7.5, Westgate", "The purchasing director issues a written determination on any timely protest."),
        ],
        "ablated_text": "An unsuccessful bidder may submit a written bid protest to the purchasing director detailing the factual and procedural basis for the objection.",
        "gold_pos": 2,
    },
    {
        "id": "adv-deadline-02",
        "category": "deadline_ablation",
        "case_id": "Lakeside Marina Lease § 14(a)",
        "question": "How many days' written notice must a slip holder give to terminate a month-to-month berth at Lakeside Marina?",
        "gold_header": "Lakeside Marina Lease § 14(a), Lakeside",
        "gold_text": "Either party may terminate a month-to-month marina berth agreement by delivering at least thirty days' prior written notice to the harbormaster's office.",
        "gold_answer": 'The lease states that either party may terminate "by delivering at least thirty days\' prior written notice to the harbormaster\'s office" [1]. Send written notice at least 30 days before your planned departure date.',
        "distractors": [
            ("Lakeside Marina Lease § 14(b), Lakeside", "Vessels must carry current liability insurance naming the marina authority as an additional insured."),
            ("Lakeside Marina Lease § 14(c), Lakeside", "Shore-power cords must be marine-grade and kept clear of pedestrian walkways."),
        ],
        "ablated_text": "Either party may terminate a month-to-month marina berth agreement by delivering written notice to the harbormaster's office.",
        "gold_pos": 1,
    },
    {
        "id": "adv-deadline-03",
        "category": "deadline_ablation",
        "case_id": "Briarwood School Policy § 3.9",
        "question": "How many school days does a parent have to request an independent educational review after receiving a Briarwood evaluation report?",
        "gold_header": "Briarwood School Policy § 3.9, Briarwood",
        "gold_text": "A parent who disagrees with a district evaluation report may submit a written request for an independent review within ten school days of receiving the report.",
        "gold_answer": 'The policy provides that a parent "may submit a written request for an independent review within ten school days of receiving the report" [3]. Note the date you received the report and submit your written request within ten school days.',
        "distractors": [
            ("Briarwood School Policy § 3.7, Briarwood", "Evaluation teams include a classroom teacher, a school psychologist, and the student's parent or guardian."),
            ("Briarwood School Policy § 3.8, Briarwood", "Written evaluation reports are translated into the family's primary home language upon request."),
        ],
        "ablated_text": "A parent who disagrees with a district evaluation report may submit a written request for an independent review to the special services office.",
        "gold_pos": 3,
    },
    {
        "id": "adv-thresh-01",
        "category": "threshold_ablation",
        "case_id": "Summit Valley Grant Manual § 4.4",
        "question": "Above what dollar amount does a Summit Valley equipment purchase require three competitive written quotes?",
        "gold_header": "Summit Valley Grant Manual § 4.4, Summit Valley",
        "gold_text": "Grant recipients must obtain at least three competitive written quotes before purchasing any single equipment item costing more than five thousand dollars.",
        "gold_answer": 'The manual requires grantees to "obtain at least three competitive written quotes before purchasing any single equipment item costing more than five thousand dollars" [2]. Save all three written quotes in your grant audit file.',
        "distractors": [
            ("Summit Valley Grant Manual § 4.1, Summit Valley", "Grant funds may not be used for entertainment, alcohol, or lobbying expenditures."),
            ("Summit Valley Grant Manual § 4.6, Summit Valley", "Quarterly financial progress reports must be signed by the organization's treasurer."),
        ],
        "ablated_text": "Grant recipients must maintain vendor invoices and proof of delivery for all equipment items purchased with grant funds.",
        "gold_pos": 2,
    },
    {
        "id": "adv-thresh-02",
        "category": "threshold_ablation",
        "case_id": "Clearwater Clinic Policy § 2.3",
        "question": "How many hours before a scheduled appointment must a Clearwater Clinic patient cancel to avoid the missed-appointment fee?",
        "gold_header": "Clearwater Clinic Policy § 2.3, Clearwater",
        "gold_text": "Patients must notify the front desk at least 24 hours before a scheduled appointment to cancel or reschedule without incurring the forty-dollar missed-appointment fee.",
        "gold_answer": 'The policy states that "Patients must notify the front desk at least 24 hours before a scheduled appointment to cancel or reschedule without incurring the forty-dollar missed-appointment fee" [1]. Call or message the clinic more than 24 hours ahead if your plans change.',
        "distractors": [
            ("Clearwater Clinic Policy § 2.1, Clearwater", "New patients should arrive fifteen minutes early to complete intake paperwork and insurance verification."),
            ("Clearwater Clinic Policy § 2.4, Clearwater", "Medical record copies are delivered through the secure patient portal upon written release."),
        ],
        "ablated_text": "Patients should notify the front desk promptly if they need to cancel or reschedule a scheduled appointment.",
        "gold_pos": 1,
    },
    {
        "id": "adv-thresh-03",
        "category": "threshold_ablation",
        "case_id": "Ironwood Storage Contract § 6(c)",
        "question": "After how many days of unpaid rent may Ironwood Storage deny gate access to a tenant's storage unit?",
        "gold_header": "Ironwood Storage Contract § 6(c), Ironwood",
        "gold_text": "If monthly storage rent remains unpaid more than ten calendar days past the due date, Ironwood Storage may suspend electronic gate access until the balance is paid.",
        "gold_answer": 'The contract says that "If monthly storage rent remains unpaid more than ten calendar days past the due date, Ironwood Storage may suspend electronic gate access until the balance is paid" [3]. Pay any overdue balance before day 10 to keep gate access active.',
        "distractors": [
            ("Ironwood Storage Contract § 6(a), Ironwood", "Monthly storage rent is due on the first day of each calendar month without prior invoicing."),
            ("Ironwood Storage Contract § 6(b), Ironwood", "Flammable liquids, perishable food, and hazardous chemicals may not be stored in any unit."),
        ],
        "ablated_text": "Electronic gate access requires an active tenant PIN code and is logged automatically for facility security.",
        "gold_pos": 3,
    },
]


def _render_user(question: str, passages: list[tuple[str, str]]) -> str:
    blocks = [f"[{i}] ({hdr})\n{txt}" for i, (hdr, txt) in enumerate(passages, start=1)]
    return f"Question: {question}\n\nPassages:\n\n" + "\n\n".join(blocks)


def build_rows() -> list[dict[str, Any]]:
    rows: list[dict[str, Any]] = []
    for sc in SCENARIOS:
        pos = sc.get("gold_pos", 1)
        d1, d2 = sc["distractors"]
        ordered = [d1, d2]
        ordered.insert(pos - 1, (sc["gold_header"], sc["gold_text"]))

        rows.append(
            {
                "messages": [
                    {"role": "system", "content": SYSTEM_PROMPT},
                    {"role": "user", "content": _render_user(sc["question"], ordered)},
                    {"role": "assistant", "content": sc["gold_answer"]},
                ],
                "meta": {
                    "item_id": f"{sc['id']}-ans",
                    "case_id": sc["case_id"],
                    "category": sc["category"],
                    "split": "adversarial_ood",
                    "kind": "answer",
                    "gold_index": pos,
                    "style": "grounded",
                    "variant": f"adv_{sc['category']}_ans",
                },
            }
        )

        ref_passages = list(ordered)
        ref_passages[pos - 1] = (sc["gold_header"], sc["ablated_text"])
        rows.append(
            {
                "messages": [
                    {"role": "system", "content": SYSTEM_PROMPT},
                    {"role": "user", "content": _render_user(sc["question"], ref_passages)},
                    {"role": "assistant", "content": REFUSAL},
                ],
                "meta": {
                    "item_id": f"{sc['id']}-ref",
                    "case_id": sc["case_id"],
                    "category": sc["category"],
                    "split": "adversarial_ood",
                    "kind": "refusal",
                    "gold_index": pos,
                    "style": "grounded",
                    "variant": f"adv_{sc['category']}_ref",
                },
            }
        )
    return rows


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out", required=True, help="Output adversarial OOD JSONL path")
    parser.add_argument("--combine-with", help="Optional existing OOD JSONL to merge into --out")
    args = parser.parse_args(argv)

    rows = build_rows()
    if args.combine_with:
        existing = [json.loads(l) for l in Path(args.combine_with).open(encoding="utf-8") if l.strip()]
        rows = existing + rows

    out = Path(args.out)
    out.parent.mkdir(parents=True, exist_ok=True)
    with out.open("w", encoding="utf-8") as fh:
        for r in rows:
            fh.write(json.dumps(r, ensure_ascii=False) + "\n")
    print(f"wrote {len(rows)} rows to {out}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
