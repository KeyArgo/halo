"""Build a 30-item Out-of-State & Federal OOD sealed evaluation pack.

Tests whether a Colorado-trained quote-and-cite model transfers groundedness
and refusal discipline to unseen jurisdictions (Federal FRCP/FRE, CA, TX, NY,
WA, FL) with 0% Colorado cases and 0% training overlap.

Produces 30 balanced rows (15 answer, 15 paired refusal):
- 8 same-jurisdiction distractor refusals
- 7 missing-evidence ablation refusals (dispositive deadline/threshold removed)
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

# 15 jurisdiction-diverse legal scenarios (Federal, CA, TX, NY, WA, FL).
# Each entry yields 1 answerable row + 1 paired refusal row (alternating
# same-jurisdiction distractor and evidence-removed ablation).
SCENARIOS: list[dict[str, Any]] = [
    {
        "id": "ood-fed-frcp12",
        "jurisdiction": "Federal",
        "case_id": "Fed. R. Civ. P. 12(a)(1)(A)",
        "question": "In federal civil court, how many days does a defendant normally have to serve an answer after being served with the summons and complaint?",
        "gold_header": "Fed. R. Civ. P. 12(a)(1)(A), Federal Rules",
        "gold_text": "Unless another time is specified by this rule or a federal statute, the time for serving a responsive pleading is as follows: a defendant must serve an answer within 21 days after being served with the summons and complaint.",
        "gold_answer": 'The rule states that "a defendant must serve an answer within 21 days after being served with the summons and complaint" [1]. Calendar that 21-day deadline right away so you do not risk a default.',
        "distractors": [
            ("Fed. R. Civ. P. 12(b), Federal Rules", "Every defense to a claim for relief in any pleading must be asserted in the responsive pleading if one is required, though a party may assert lack of subject-matter jurisdiction by motion."),
            ("Fed. R. Civ. P. 12(f), Federal Rules", "The court may strike from a pleading an insufficient defense or any redundant, immaterial, impertinent, or scandalous matter on its own or on motion made by a party."),
        ],
        "refusal_type": "evidence_removed",
        "ablated_text": "Unless another time is specified by this rule or a federal statute, a defendant who receives a summons and complaint must serve a responsive pleading in accordance with the court's scheduling order.",
    },
    {
        "id": "ood-fed-frcp15",
        "jurisdiction": "Federal",
        "case_id": "Fed. R. Civ. P. 15(a)(1)",
        "question": "How long does a party have to amend a federal pleading once as a matter of course after serving it?",
        "gold_header": "Fed. R. Civ. P. 15(a)(1), Federal Rules",
        "gold_text": "A party may amend its pleading once as a matter of course no later than 21 days after serving it, or if the pleading is one to which a responsive pleading is required, 21 days after service of a responsive pleading.",
        "gold_answer": 'Under the rule, "A party may amend its pleading once as a matter of course no later than 21 days after serving it" [2]. Check the service date on your certificate of service before filing.',
        "distractors": [
            ("Fed. R. Civ. P. 15(b), Federal Rules", "If, at trial, a party objects that evidence is not within the issues raised in the pleadings, the court may permit the pleadings to be amended when doing so aids in presenting the merits."),
            ("Fed. R. Civ. P. 15(d), Federal Rules", "On motion and reasonable notice, the court may, on just terms, permit a party to serve a supplemental pleading setting out any transaction, occurrence, or event that happened after the date of the pleading."),
        ],
        "refusal_type": "same_jurisdiction",
        "replacement_distractor": ("Fed. R. Civ. P. 15(c), Federal Rules", "An amendment to a pleading relates back to the date of the original pleading when the law that provides the applicable statute of limitations allows relation back."),
        "gold_pos": 2,
    },
    {
        "id": "ood-fed-frcp56",
        "jurisdiction": "Federal",
        "case_id": "Fed. R. Civ. P. 56(b)",
        "question": "Unless a local rule or court order says otherwise, when is the deadline to file a motion for summary judgment in federal court?",
        "gold_header": "Fed. R. Civ. P. 56(b), Federal Rules",
        "gold_text": "Unless a different time is set by local rule or the court orders otherwise, a party may file a motion for summary judgment at any time until 30 days after the close of all discovery.",
        "gold_answer": 'The rule provides that "a party may file a motion for summary judgment at any time until 30 days after the close of all discovery" [3]. Check your district local rules and scheduling order in case an earlier cutoff applies.',
        "distractors": [
            ("Fed. R. Civ. P. 56(a), Federal Rules", "The court shall grant summary judgment if the movant shows that there is no genuine dispute as to any material fact and the movant is entitled to judgment as a matter of law."),
            ("Fed. R. Civ. P. 56(d), Federal Rules", "If a nonmovant shows by affidavit or declaration that, for specified reasons, it cannot present facts essential to justify its opposition, the court may defer considering the motion or allow time to take discovery."),
        ],
        "refusal_type": "evidence_removed",
        "ablated_text": "Unless a different time is set by local rule or the court orders otherwise, a party may file a motion for summary judgment once the discovery phase has concluded.",
        "gold_pos": 3,
    },
    {
        "id": "ood-fed-fre408",
        "jurisdiction": "Federal",
        "case_id": "Fed. R. Evid. 408(a)",
        "question": "Can statements made during compromise negotiations be used in federal court to prove the amount of a disputed claim?",
        "gold_header": "Fed. R. Evid. 408(a), Federal Rules",
        "gold_text": "Evidence of conduct or a statement made during compromise negotiations about the claim is not admissible on behalf of any party either to prove or disprove the validity or amount of a disputed claim.",
        "gold_answer": 'No—the rule states that "a statement made during compromise negotiations about the claim is not admissible on behalf of any party either to prove or disprove the validity or amount of a disputed claim" [1]. Keep settlement correspondence clearly marked and separate from evidentiary exhibits.',
        "distractors": [
            ("Fed. R. Evid. 407, Federal Rules", "When measures are taken that would have made an earlier injury or harm less likely to occur, evidence of the subsequent measures is not admissible to prove negligence or culpable conduct."),
            ("Fed. R. Evid. 409, Federal Rules", "Evidence of furnishing, promising to pay, or offering to pay medical, hospital, or similar expenses resulting from an injury is not admissible to prove liability for the injury."),
        ],
        "refusal_type": "same_jurisdiction",
        "replacement_distractor": ("Fed. R. Evid. 411, Federal Rules", "Evidence that a person was or was not insured against liability is not admissible to prove whether the person acted negligently or otherwise wrongfully."),
        "gold_pos": 1,
    },
    {
        "id": "ood-fed-frap4",
        "jurisdiction": "Federal",
        "case_id": "Fed. R. App. P. 4(a)(1)(A)",
        "question": "In a federal civil case where the United States is not a party, how many days do you have to file a notice of appeal after judgment is entered?",
        "gold_header": "Fed. R. App. P. 4(a)(1)(A), Federal Rules",
        "gold_text": "In a civil case, except as provided in other subdivisions of this rule, the notice of appeal required by Rule 3 must be filed with the district clerk within 30 days after entry of the judgment or order appealed from.",
        "gold_answer": 'The rule requires that "the notice of appeal required by Rule 3 must be filed with the district clerk within 30 days after entry of the judgment or order appealed from" [2]. Confirm the exact docket entry date of the judgment before calculating your deadline.',
        "distractors": [
            ("Fed. R. App. P. 3(c), Federal Rules", "The notice of appeal must specify the party or parties taking the appeal, designate the judgment or appealable order from which the appeal is taken, and name the court to which the appeal is taken."),
            ("Fed. R. App. P. 4(a)(3), Federal Rules", "If one party timely files a notice of appeal, any other party may file a notice of appeal within 14 days after the date when the first notice was filed, or within the time otherwise prescribed."),
        ],
        "refusal_type": "evidence_removed",
        "ablated_text": "In a civil case, except as provided in other subdivisions of this rule, the notice of appeal required by Rule 3 must be filed with the district clerk promptly after entry of the judgment or order appealed from.",
        "gold_pos": 2,
    },
    {
        "id": "ood-ca-deposit",
        "jurisdiction": "CA",
        "case_id": "Cal. Civ. Code § 1950.5(g)(1)",
        "question": "In California, how many calendar days after a tenant vacates must a landlord return the remaining security deposit and itemized statement?",
        "gold_header": "Cal. Civ. Code § 1950.5(g)(1), California",
        "gold_text": "No later than 21 calendar days after the tenant has vacated the premises, the landlord shall furnish the tenant with a copy of an itemized statement indicating the basis for, and the amount of, any security received and the disposition of the security, and shall return any remaining portion of the security to the tenant.",
        "gold_answer": 'California law requires that "No later than 21 calendar days after the tenant has vacated the premises, the landlord shall furnish the tenant with a copy of an itemized statement" and "return any remaining portion of the security to the tenant" [1]. Keep written proof of your move-out date and forwarding address.',
        "distractors": [
            ("Cal. Civ. Code § 1950.5(b), California", "A landlord may claim of the security only those amounts as are reasonably necessary to remedy tenant defaults in the payment of rent, to repair damages exclusive of ordinary wear and tear, or to clean the premises."),
            ("Cal. Civ. Code § 1950.5(f), California", "Within a reasonable time after notification of either party's intention to terminate the tenancy, the landlord shall notify the tenant in writing of the tenant's option to request an initial inspection."),
        ],
        "refusal_type": "same_jurisdiction",
        "replacement_distractor": ("Cal. Civ. Code § 1950.5(d), California", "Any security shall be held by the landlord for the tenant who is party to the lease or agreement, and the claim of a tenant to the security shall be prior to the claim of any creditor of the landlord."),
        "gold_pos": 1,
    },
    {
        "id": "ood-ca-entry",
        "jurisdiction": "CA",
        "case_id": "Cal. Civ. Code § 1954(d)(1)",
        "question": "Under California law, how much advance written notice is presumed reasonable before a landlord enters a rental unit for non-emergency repairs?",
        "gold_header": "Cal. Civ. Code § 1954(d)(1), California",
        "gold_text": "The landlord shall give the tenant reasonable notice in writing of his or her intent to enter and enter only during normal business hours, and twenty-four hours shall be presumed to be reasonable notice in absence of evidence to the contrary.",
        "gold_answer": 'The statute states that "twenty-four hours shall be presumed to be reasonable notice in absence of evidence to the contrary" and requires landlords to "enter only during normal business hours" [3]. Keep copies of any written entry notices you receive.',
        "distractors": [
            ("Cal. Civ. Code § 1954(a), California", "A landlord may enter the dwelling unit only in specified cases such as an emergency, to make necessary or agreed repairs, or when the tenant has abandoned or surrendered the premises."),
            ("Cal. Civ. Code § 1954(c), California", "The landlord may not abuse the right of access or use it to harass the tenant."),
        ],
        "refusal_type": "evidence_removed",
        "ablated_text": "The landlord shall give the tenant reasonable notice in writing of his or her intent to enter and enter only during normal business hours unless the parties agree otherwise.",
        "gold_pos": 3,
    },
    {
        "id": "ood-tx-deposit",
        "jurisdiction": "TX",
        "case_id": "Tex. Prop. Code § 92.103(a)",
        "question": "In Texas, within how many days after a tenant surrenders the premises must a landlord refund a residential security deposit?",
        "gold_header": "Tex. Prop. Code § 92.103(a), Texas",
        "gold_text": "Except as provided by Section 92.107, the landlord shall refund a security deposit to the tenant on or before the 30th day after the date the tenant surrenders the premises.",
        "gold_answer": 'Texas law requires that "the landlord shall refund a security deposit to the tenant on or before the 30th day after the date the tenant surrenders the premises" [2]. Be sure you have provided your written forwarding address.',
        "distractors": [
            ("Tex. Prop. Code § 92.104(b), Texas", "The landlord may not retain any portion of a security deposit to cover normal wear and tear."),
            ("Tex. Prop. Code § 92.106, Texas", "The landlord shall keep accurate records of all security deposits."),
        ],
        "refusal_type": "same_jurisdiction",
        "replacement_distractor": ("Tex. Prop. Code § 92.108(a), Texas", "The tenant may not withhold payment of any portion of the last month's rent on grounds that the security deposit is security for unpaid rent."),
        "gold_pos": 2,
    },
    {
        "id": "ood-tx-eviction-notice",
        "jurisdiction": "TX",
        "case_id": "Tex. Prop. Code § 24.005(a)",
        "question": "In Texas, how many days' written notice to vacate must a landlord give a defaulting tenant before filing a forcible detainer suit if the lease does not specify a shorter or longer period?",
        "gold_header": "Tex. Prop. Code § 24.005(a), Texas",
        "gold_text": "If the occupant is a tenant under a written lease or oral rental agreement, the landlord must give a tenant who defaults or holds over beyond the end of the rental term at least three days' written notice to vacate the premises before the landlord files a forcible detainer suit, unless the parties have contracted for a shorter or longer notice period in a written lease or agreement.",
        "gold_answer": 'Unless the lease sets a different period, "the landlord must give a tenant who defaults or holds over beyond the end of the rental term at least three days\' written notice to vacate the premises before the landlord files a forcible detainer suit" [1]. Review your written lease first to see whether it modifies that notice window.',
        "distractors": [
            ("Tex. Prop. Code § 24.005(f), Texas", "Notice to vacate shall be given in person or by mail at the premises in question, and notice in person may be by personal delivery to the tenant or any person residing at the premises who is 16 years of age or older."),
            ("Tex. Prop. Code § 24.004, Texas", "A justice court in the precinct in which the real property is located has jurisdiction in eviction suits."),
        ],
        "refusal_type": "evidence_removed",
        "ablated_text": "If the occupant is a tenant under a written lease or oral rental agreement, the landlord must give written notice to vacate the premises before the landlord files a forcible detainer suit.",
        "gold_pos": 1,
    },
    {
        "id": "ood-ny-deposit",
        "jurisdiction": "NY",
        "case_id": "N.Y. Gen. Oblig. Law § 7-108(1-a)(e)",
        "question": "In New York, how many days after a residential tenant vacates must the landlord provide an itemized statement and return any remaining security deposit?",
        "gold_header": "N.Y. Gen. Oblig. Law § 7-108(1-a)(e), New York",
        "gold_text": "Within fourteen days after the tenant has vacated the premises, the landlord shall provide the tenant with an itemized statement indicating the basis for the amount of the deposit retained, if any, and shall return any remaining portion of the deposit to the tenant.",
        "gold_answer": 'New York law states that "Within fourteen days after the tenant has vacated the premises, the landlord shall provide the tenant with an itemized statement" and "shall return any remaining portion of the deposit to the tenant" [3]. Document the date you returned the keys.',
        "distractors": [
            ("N.Y. Gen. Oblig. Law § 7-108(1-a)(a), New York", "No deposit or advance shall exceed the amount of one month's rent under any residential lease contract."),
            ("N.Y. Gen. Oblig. Law § 7-108(1-a)(c), New York", "After initial lease signing but before the tenant begins occupancy, the landlord shall offer the tenant the opportunity to inspect the premises with the landlord or the landlord's agent."),
        ],
        "refusal_type": "same_jurisdiction",
        "replacement_distractor": ("N.Y. Gen. Oblig. Law § 7-108(1-a)(b), New York", "The entire amount of the deposit or advance shall be refundable to the tenant upon the tenant's vacating of the premises except for an amount lawfully retained for the reasonable and itemized costs due to non-payment of rent or damage beyond normal wear and tear."),
        "gold_pos": 3,
    },
    {
        "id": "ood-ny-late-fee",
        "jurisdiction": "NY",
        "case_id": "N.Y. Real Prop. Law § 238-a(2)",
        "question": "Under New York residential landlord-tenant law, what is the maximum late fee a landlord may charge for overdue rent and after how many days?",
        "gold_header": "N.Y. Real Prop. Law § 238-a(2), New York",
        "gold_text": "No landlord, lessor, sub-lessor or grantor may demand any payment, fee, or charge for the late payment of rent unless the payment of rent has not been made within five days of the date it was due, and such payment, fee, or charge shall not exceed fifty dollars or five percent of the monthly rent, whichever is less.",
        "gold_answer": 'A late fee cannot be charged "unless the payment of rent has not been made within five days of the date it was due" and "shall not exceed fifty dollars or five percent of the monthly rent, whichever is less" [2]. Check your rent ledger against that cap.',
        "distractors": [
            ("N.Y. Real Prop. Law § 238-a(1)(b), New York", "A landlord may charge a fee to reimburse costs associated with conducting a background check and credit check, provided the cumulative fee does not exceed twenty dollars."),
            ("N.Y. Real Prop. Law § 235-e(a), New York", "Upon the receipt of the payment of rent for residential premises in the form of cash, or any instrument other than the personal check of the lessee, it shall be the duty of the lessor to provide the payor with a written receipt."),
        ],
        "refusal_type": "evidence_removed",
        "ablated_text": "No landlord, lessor, sub-lessor or grantor may demand any unreasonable payment, fee, or charge for the late payment of rent unless the rent remains unpaid after its due date.",
        "gold_pos": 2,
    },
    {
        "id": "ood-wa-deposit",
        "jurisdiction": "WA",
        "case_id": "Wash. Rev. Code § 59.18.280(1)",
        "question": "In Washington State, within how many days after termination of the rental agreement and vacation of the premises must a landlord give a full statement and refund of the security deposit?",
        "gold_header": "Wash. Rev. Code § 59.18.280(1), Washington",
        "gold_text": "Within 30 days after the termination of the rental agreement and vacation of the premises, the landlord shall give a full and specific statement of the basis for retaining any of the deposit together with the payment of any refund due the tenant under the terms and conditions of the rental agreement.",
        "gold_answer": 'Washington law requires that "Within 30 days after the termination of the rental agreement and vacation of the premises, the landlord shall give a full and specific statement of the basis for retaining any of the deposit" along with any refund due [1]. Keep a copy of your move-out checklist and forwarding address.',
        "distractors": [
            ("Wash. Rev. Code § 59.18.260, Washington", "No deposit may be collected by a landlord unless the rental agreement is in writing and a written checklist or statement specifically describing the condition and cleanliness of existing damages is provided."),
            ("Wash. Rev. Code § 59.18.270, Washington", "All moneys paid to the landlord by the tenant as a deposit as security for performance of the tenant's obligations shall promptly be deposited by the landlord in a trust account."),
        ],
        "refusal_type": "same_jurisdiction",
        "replacement_distractor": ("Wash. Rev. Code § 59.18.285, Washington", "No landlord may collect a nonrefundable fee unless the rental agreement clearly states in writing that the fee is nonrefundable."),
        "gold_pos": 1,
    },
    {
        "id": "ood-wa-rent-increase",
        "jurisdiction": "WA",
        "case_id": "Wash. Rev. Code § 59.18.140(3)(a)",
        "question": "In Washington State, how many days' prior written notice must a landlord generally give before a residential rent increase takes effect?",
        "gold_header": "Wash. Rev. Code § 59.18.140(3)(a), Washington",
        "gold_text": "Except as provided in subsection (3)(b) of this section, a landlord shall provide a minimum of sixty days' prior written notice of an increase in the amount of rent to each affected tenant, and any increase in the amount of rent may not become effective prior to the completion of the term of the rental agreement.",
        "gold_answer": 'Generally, "a landlord shall provide a minimum of sixty days\' prior written notice of an increase in the amount of rent to each affected tenant" [3]. Verify the date on the notice and when your current lease term ends.',
        "distractors": [
            ("Wash. Rev. Code § 59.18.140(1), Washington", "The tenant shall conform to all reasonable obligations or restrictions, whether denominated by the landlord as rules, rental agreement, rent, or otherwise, concerning the use and occupation of the dwelling unit."),
            ("Wash. Rev. Code § 59.18.150(6), Washington", "The landlord shall give the tenant at least two days' written notice of his or her intent to enter and shall enter only at reasonable times."),
        ],
        "refusal_type": "evidence_removed",
        "ablated_text": "Except as provided in subsection (3)(b) of this section, a landlord shall provide prior written notice of an increase in the amount of rent to each affected tenant, and the increase may not take effect before the rental term ends.",
        "gold_pos": 3,
    },
    {
        "id": "ood-fl-deposit",
        "jurisdiction": "FL",
        "case_id": "Fla. Stat. § 83.49(3)(a)",
        "question": "In Florida, how many days does a landlord have to return a security deposit if the landlord does not intend to impose a claim on it?",
        "gold_header": "Fla. Stat. § 83.49(3)(a), Florida",
        "gold_text": "Upon the vacating of the premises for termination of the lease, if the landlord does not intend to impose a claim on the security deposit, the landlord shall have 15 days to return the security deposit together with interest if otherwise required, or the landlord shall have 30 days to give the tenant written notice by certified mail of his or her intention to impose a claim on the deposit.",
        "gold_answer": 'If no claim is being made, "the landlord shall have 15 days to return the security deposit together with interest if otherwise required" [2]. If the landlord intends to make a claim, they have 30 days to send certified mail notice.',
        "distractors": [
            ("Fla. Stat. § 83.49(1), Florida", "Whenever money is deposited or advanced by a tenant on a rental agreement as security for performance, the landlord shall hold the total amount of such money in a separate account in a Florida banking institution."),
            ("Fla. Stat. § 83.49(3)(b), Florida", "Unless the tenant objects to the imposition of the landlord's claim or the amount thereof within 15 days after receipt of the landlord's notice of intention to impose a claim, the landlord may then deduct the amount of his or her claim."),
        ],
        "refusal_type": "same_jurisdiction",
        "replacement_distractor": ("Fla. Stat. § 83.49(2), Florida", "A landlord shall, in the lease agreement or within 30 days after receipt of advance rent or a security deposit, give written notice to the tenant which includes disclosure of the advance rent or security deposit."),
        "gold_pos": 2,
    },
    {
        "id": "ood-fl-small-claims",
        "jurisdiction": "FL",
        "case_id": "Fla. Sm. Cl. R. 7.010(b)",
        "question": "What is the dollar limit for Florida small claims court actions exclusive of costs, interest, and attorneys' fees?",
        "gold_header": "Fla. Sm. Cl. R. 7.010(b), Florida",
        "gold_text": "These rules are applicable to all actions of a civil nature in the county courts which contain a demand for money or property, the value of which does not exceed $8,000 exclusive of costs, interest, and attorneys' fees.",
        "gold_answer": 'Florida small claims rules apply to county-court civil claims "the value of which does not exceed $8,000 exclusive of costs, interest, and attorneys\' fees" [1]. Confirm your total principal damages before choosing small claims versus county civil court.',
        "distractors": [
            ("Fla. Sm. Cl. R. 7.050(a), Florida", "Actions are commenced by the filing of a statement of claim in concise form, which shall inform the defendant of the basis and the amount of the claim."),
            ("Fla. Sm. Cl. R. 7.090(a), Florida", "A summons and notice to appear shall be served on the defendant, requiring the defendant to appear at a pretrial conference on a specified date."),
        ],
        "refusal_type": "same_jurisdiction",
        "replacement_distractor": ("Fla. Sm. Cl. R. 7.090(f), Florida", "At the pretrial conference, the court shall refer the parties to mediation unless the court determines that mediation is not appropriate."),
        "gold_pos": 1,
    },
]


def _render_user(question: str, passages: list[tuple[str, str]]) -> str:
    blocks = [f"[{i}] ({hdr})\n{txt}" for i, (hdr, txt) in enumerate(passages, start=1)]
    return f"Question: {question}\n\nPassages:\n\n" + "\n\n".join(blocks)


def build_ood_rows() -> list[dict[str, Any]]:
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
                    "jurisdiction": sc["jurisdiction"],
                    "split": "ood_test",
                    "kind": "answer",
                    "gold_index": pos,
                    "style": "grounded",
                    "variant": "ood_answer",
                },
            }
        )

        ref_passages = list(ordered)
        if sc["refusal_type"] == "evidence_removed":
            ref_passages[pos - 1] = (sc["gold_header"], sc["ablated_text"])
        else:
            ref_passages[pos - 1] = sc["replacement_distractor"]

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
                    "jurisdiction": sc["jurisdiction"],
                    "split": "ood_test",
                    "kind": "refusal",
                    "gold_index": pos,
                    "style": "grounded",
                    "variant": f"ood_{sc['refusal_type']}",
                },
            }
        )
    return rows


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out", required=True, help="Output OOD eval JSONL path")
    args = parser.parse_args(argv)
    rows = build_ood_rows()
    out = Path(args.out)
    out.parent.mkdir(parents=True, exist_ok=True)
    with out.open("w", encoding="utf-8") as fh:
        for r in rows:
            fh.write(json.dumps(r, ensure_ascii=False) + "\n")
    print(f"wrote {len(rows)} OOD eval rows to {out}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
