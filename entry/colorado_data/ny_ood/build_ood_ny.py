"""Build a 60-row New York OOD eval pack in this repo's construction pattern.

30 hand-crafted New York scenarios (statutes scraped into raw/, passage spans
extracted verbatim) -> 60 balanced rows (30 answer + 30 paired refusal):
14 evidence_removed ablations + 16 same_jurisdiction distractor replacements.
3 short passages per item, gold_index spread over [1][2][3], the shared
HALO system prompt, the shared user rendering and meta schema.

Build-time guarantees (asserted by the build and by tests/):
- every gold passage is a verbatim substring of its raw/ source;
- every scenario's decisive fact appears in the gold passage;
- every refusal variant removes/replaces that decisive fact, so the paired
  refusal row is genuinely unanswerable;
- all 30 reference answers and 30 reference refusals PASS check.py
  with style="grounded".

Run:  python -m entry.colorado_data.ny_ood.build_ood_ny --out ./data/ood_ny60.jsonl
"""
from __future__ import annotations

import json
from pathlib import Path

HERE = Path(__file__).resolve().parent
RAW = HERE / "raw"

SYSTEM_PROMPT = (
    "Answer helpfully from the passages. Explain in plain English and suggest practical next steps. "
    "Whenever you state what a court or the law says, quote the passage word for word in double quotes "
    "and cite it like [n]. Never name a case, statute or rule that is not in the passages. "
    "If the passages don't answer the question, start with: The provided passages do not answer this question. "
    "Then you may say what kind of source to look for, without naming any case or statute."
)
REFUSAL = "The provided passages do not answer this question."


def _norm(s: str) -> str:
    return " ".join((s or "").split())


def ext(src: str, start: str, end: str) -> str:
    """Extract the verbatim normalized span [start..end inclusive] from a raw source."""
    raw = _norm((RAW / f"{src}.md").read_text())
    i = raw.find(start)
    assert i >= 0, f"start probe not found in {src}: {start[:60]}"
    j = raw.find(end, i)
    assert j >= 0, f"end probe not found in {src}: {end[:60]}"
    return raw[i : j + len(end)]


# ---- verbatim passage library (extracted from raw sources) ----
RPAPL711 = ext("RPAPL-711", "The tenant has defaulted in the payment of rent",
               "as prescribed in section seven hundred thirty-five of this article.")
RPAPL733 = ext("RPAPL-733", "Except as provided in section seven hundred thirty-two",
               "noticed to be heard.")
RPAPL749 = ext("RPAPL-749", "The officer to whom the warrant is directed",
               "between the hours of sunrise and sunset.")
RPL235B = ext("RPP-235-B", "In every written or oral lease or rental agreement",
              "detrimental to their life, health or safety.")
RPL227 = ext("RPP-227", "Where any building, which is leased or occupied",
             "rent for the time subsequent to the surrender.")
RPL227B = ext("RPP-227-B", "there shall be implied a covenant by the lessor or owner",
              "signed such lease or contract.")
RPL227C = ext("RPP-227-C", "In any lease or rental agreement covering premises occupied",
              "in accordance with subdivision two of this section.")
RPL226CB = ext("RPP-226-C", "If the tenant has occupied the unit for less than one year",
               "at least thirty days' notice.")
RPL226CC = ext("RPP-226-C", "If the tenant has occupied the unit for more than one year but less than two years",
               "at least sixty days' notice.")
RPL226CD = ext("RPP-226-C", "If the tenant has occupied the unit for more than two years",
               "at least ninety days' notice.")
RPL235F = ext("RPP-235-F", "Any lease or rental agreement for residential premises entered into by one tenant",
              "as his primary residence.")
GOL7108A = ext("GOL-7-108", "No deposit or advance shall exceed",
               "subdivision six of this section.")
GOL5905 = ext("GOL-5-905", "No provision of a lease of any real property",
              "existence of such provision in the lease.")
CPLR3215 = ext("CPLR-3215", "If the plaintiff fails to take proceedings",
               "why the complaint should not be dismissed.")
CPLR5513 = ext("CPLR-5513", "An appeal as of right must be taken",
               "thirty days thereof.")
CPLR306B = ext("CPLR-306-B", "Service of the summons and complaint, summons with notice",
               "the applicable statute of limitations expires.")
CCA1801 = ext("UDCA-1801", "The term", "exclusive of interest and costs")

# ---- second wave (scenarios 16-30) ----
RPAPL735M = ext("RPAPL-735", "within one day after such delivering", "regular first class mail")
RPAPL745D = ext("RPAPL-745", "the court may, upon consideration of the equities",
               "established without the use of expert testimony.")
RPAPL753CURE = ext("RPAPL-753", "In the event that such proceeding is based upon a claim",
                   "may correct such breach.")
RPAPL749B = ext("RPAPL-749", "Such officer shall check such property for the presence of a companion animal",
                "safe and proper care of such companion animal or animals.")
CPLR2214B = ext("CPLR-2214", "A notice of motion and supporting affidavits shall be served at least eight days",
                "at least two days before such time.")
CPLR5015A1 = ext("CPLR-5015", "excusable default, if such motion is made within one year",
                 "within one year after such entry")
CPLR3212A = ext("CPLR-3212", "If no such date is set by the court", "on good cause shown.")
CPLR308_2 = ext("CPLR-308", "by delivering the summons within the state to a person of suitable age and discretion",
                "at his or her last known residence")
CPLR308_1 = ext("CPLR-308", "Personal service upon a natural person shall be made by any of the following methods",
                 "to the person to be served")
GOL7103 = ext("GOL-7-103", "shall continue to be the money of the person making such deposit",
              "become an asset of the person receiving the same")
RPL231C = ext("RPP-231-C", "A rent increase is presumptively unreasonable", "(b) 10 percent.)")
RPL235E = ext("RPP-235-E", "Upon the receipt of the payment of rent for residential premises",
              "to provide the lessee with a written receipt")
RPL236 = ext("RPP-236", "may request the landlord thereunder to consent to the assignment",
             "name, business and home addresses of the proposed assignee or sublessee.")
RPL227C2A = ext("RPP-227-C", "A tenant who meets the requirements in subdivision one of this section",
                "no earlier than thirty days after such notice is delivered.")
CPLR3215A = ext("CPLR-3215", "If the plaintiff's claim is for a sum certain",
                "application may be made to the clerk within one year after the default.")

SCENARIOS = [
    {
        "id": "ny-rpapl-711-rent-demand",
        "case_id": "N.Y. RPAPL § 711(2)",
        "question": "In a New York nonpayment eviction case, how much advance notice must the written rent demand give the tenant before the landlord can file the proceeding?",
        "gold_header": "N.Y. Real Prop. Actions & Proc. Law § 711(2), New York",
        "gold_text": RPAPL711,
        "gold_answer": 'The rent demand has to come first: "a written demand of the rent has been made with at least fourteen days\' notice requiring, in the alternative, the payment of the rent, or the possession of the premises" [1]. Count the fourteen days from service and keep proof of how the demand was served.',
        "distractors": [
            ("N.Y. Real Prop. Actions & Proc. Law § 733(1), New York", RPAPL733),
            ("N.Y. Real Prop. Actions & Proc. Law § 749(2)(a), New York", RPAPL749),
        ],
        "refusal_type": "evidence_removed",
        "ablated_text": "The tenant has defaulted in the payment of rent, pursuant to the agreement under which the premises are held, and a written demand of the rent has been made requiring, in the alternative, the payment of the rent, or the possession of the premises, in the manner provided by law.",
        "gold_pos": 1,
        "decisive": "written demand of the rent has been made with at least fourteen days",
    },
    {
        "id": "ny-rpapl-733-nop-timing",
        "case_id": "N.Y. RPAPL § 733(1)",
        "question": "In a New York holdover proceeding, the notice of petition and petition must be served before the hearing date. What is the required service window?",
        "gold_header": "N.Y. Real Prop. Actions & Proc. Law § 733(1), New York",
        "gold_text": RPAPL733,
        "gold_answer": 'The window is fixed: "the notice of petition and petition shall be served at least ten and not more than seventeen days before the time at which the petition is noticed to be heard" [2]. Calendar both ends of the window when setting the hearing date.',
        "distractors": [
            ("N.Y. Real Prop. Actions & Proc. Law § 711(2), New York", RPAPL711),
            ("N.Y. Real Prop. Actions & Proc. Law § 749(2)(a), New York", RPAPL749),
        ],
        "refusal_type": "same_jurisdiction",
        "replacement_distractor": ("N.Y. Real Prop. Actions & Proc. Law § 749(2)(a), New York", RPAPL749),
        "gold_pos": 2,
        "decisive": "served at least ten and not more than seventeen days",
    },
    {
        "id": "ny-rpapl-749-warrant-notice",
        "case_id": "N.Y. RPAPL § 749(2)(a)",
        "question": "After a final judgment of eviction in New York, how much written notice must the officer give the people being evicted before executing the warrant?",
        "gold_header": "N.Y. Real Prop. Actions & Proc. Law § 749(2)(a), New York",
        "gold_text": RPAPL749,
        "gold_answer": 'The officer must warn the household in writing: "The officer to whom the warrant is directed and delivered shall give at least fourteen days\' notice, in writing and in the manner prescribed in this article for the service of a notice of petition, to the person or persons to be evicted or dispossessed" [3]. Expect execution on a business day between sunrise and sunset.',
        "distractors": [
            ("N.Y. Real Prop. Actions & Proc. Law § 711(2), New York", RPAPL711),
            ("N.Y. Real Prop. Actions & Proc. Law § 733(1), New York", RPAPL733),
        ],
        "refusal_type": "same_jurisdiction",
        "replacement_distractor": ("N.Y. Real Prop. Actions & Proc. Law § 733(1), New York", RPAPL733),
        "gold_pos": 3,
        "decisive": "officer to whom the warrant is directed and delivered shall give at least fourteen days",
    },
    {
        "id": "ny-rpl-235b-habitability",
        "case_id": "N.Y. Real Prop. Law § 235-b",
        "question": "Does a New York residential lease automatically include a landlord promise that the premises are fit to live in, even if the lease says nothing about it?",
        "gold_header": "N.Y. Real Prop. Law § 235-b(1), New York",
        "gold_text": RPL235B,
        "gold_answer": 'Yes, the promise is built into every residential lease: "the landlord or lessor shall be deemed to covenant and warrant that the premises so leased or rented and all areas used in connection therewith in common with other tenants or residents are fit for human habitation" [1]. If conditions are unhealthy or unsafe, document them in writing and consider a repair action in Housing Court.',
        "distractors": [
            ("N.Y. Real Prop. Law § 227, New York", RPL227),
            ("N.Y. Real Prop. Law § 235-f(3), New York", RPL235F),
        ],
        "refusal_type": "same_jurisdiction",
        "replacement_distractor": ("N.Y. Real Prop. Law § 227, New York", RPL227),
        "gold_pos": 1,
        "decisive": "are fit for human habitation",
    },
    {
        "id": "ny-rpl-227-surrender",
        "case_id": "N.Y. Real Prop. Law § 227",
        "question": "A rented New York building is destroyed in a fire, making it untenantable, and the tenant was not at fault. Can the tenant move out, and does rent still accrue afterwards?",
        "gold_header": "N.Y. Real Prop. Law § 227, New York",
        "gold_text": RPL227,
        "gold_answer": 'Yes on both counts: "the lessee or occupant may, if the destruction or injury occurred without his or her fault or neglect, quit and surrender possession of the leasehold premises, and of the land so leased or occupied; and he or she is not liable to pay to the lessor or owner, rent for the time subsequent to the surrender" [2]. Give the landlord written notice of the surrender and keep photos of the damage.',
        "distractors": [
            ("N.Y. Real Prop. Law § 227-b(1), New York", RPL227B),
            ("N.Y. Real Prop. Law § 227-c(1), New York", RPL227C),
        ],
        "refusal_type": "evidence_removed",
        "ablated_text": "Where any building, which is leased or occupied, is destroyed or so injured by the elements, or any other cause as to be untenantable, and unfit for occupancy, and no express agreement to the contrary has been made in writing, the lessee or occupant may pursue such remedies as may be available under the lease or otherwise provided by law.",
        "gold_pos": 2,
        "decisive": "not liable to pay to the lessor or owner",
    },
    {
        "id": "ny-rpl-227b-senior-cancel",
        "case_id": "N.Y. Real Prop. Law § 227-b(1)",
        "question": "A qualifying New York senior citizen signs a lease for senior housing. How long do they have to cancel the lease after signing it?",
        "gold_header": "N.Y. Real Prop. Law § 227-b(1), New York",
        "gold_text": RPL227B,
        "gold_answer": 'The cancellation window is short: the statute implies a covenant "to cancel such lease or contract until midnight of the third business day after which such person has signed such lease or contract" [3]. Deliver the cancellation in writing before that midnight deadline and keep proof of delivery.',
        "distractors": [
            ("N.Y. Real Prop. Law § 227, New York", RPL227),
            ("N.Y. Real Prop. Law § 227-c(1), New York", RPL227C),
        ],
        "refusal_type": "same_jurisdiction",
        "replacement_distractor": ("N.Y. Real Prop. Law § 227-c(1), New York", RPL227C),
        "gold_pos": 3,
        "decisive": "midnight of the third business day",
    },
    {
        "id": "ny-rpl-227c-dv-terminate",
        "case_id": "N.Y. Real Prop. Law § 227-c(1)",
        "question": "Under New York law, can a tenant who is a victim of domestic violence and reasonably fears staying in the apartment get out of the lease early?",
        "gold_header": "N.Y. Real Prop. Law § 227-c(1), New York",
        "gold_text": RPL227C,
        "gold_answer": 'Yes, the statute permits it: where the tenant or a household member is a victim of domestic violence and reasonably fears remaining, "such tenant shall be permitted to terminate such lease or rental agreement and quit and surrender possession of the leasehold premises and the land so leased or occupied" [1]. Follow the statute\'s termination procedure exactly and keep the documentation it requires.',
        "distractors": [
            ("N.Y. Real Prop. Law § 227, New York", RPL227),
            ("N.Y. Real Prop. Law § 227-b(1), New York", RPL227B),
        ],
        "refusal_type": "same_jurisdiction",
        "replacement_distractor": ("N.Y. Real Prop. Law § 227-b(1), New York", RPL227B),
        "gold_pos": 1,
        "decisive": "victim of domestic violence",
    },
    {
        "id": "ny-rpl-226c-rent-notice",
        "case_id": "N.Y. Real Prop. Law § 226-c(c)",
        "question": "A New York tenant has occupied their apartment for eighteen months, month to month, with no fixed lease term. What is the minimum advance written notice the landlord must give before increasing the rent?",
        "gold_header": "N.Y. Real Prop. Law § 226-c(c), New York",
        "gold_text": RPL226CC,
        "gold_answer": 'For an occupancy of more than one year but less than two, "the landlord shall provide at least sixty days\' notice" [2]. Check the notice date against your move-in date to confirm the sixty days actually covers your tenancy.',
        "distractors": [
            ("N.Y. Real Prop. Law § 226-c(b), New York", RPL226CB),
            ("N.Y. Real Prop. Law § 226-c(d), New York", RPL226CD),
        ],
        "refusal_type": "evidence_removed",
        "ablated_text": "If the tenant has occupied the unit for more than one year but less than two years, or has a lease term of at least one year but less than two years, the landlord shall provide advance written notice as the law requires.",
        "gold_pos": 2,
        "decisive": "at least sixty days",
    },
    {
        "id": "ny-rpl-235f-roommate",
        "case_id": "N.Y. Real Prop. Law § 235-f(3)",
        "question": "A New York apartment lease is signed by one tenant. Does the law let the tenant's immediate family, one additional occupant, and that occupant's dependent children live there too?",
        "gold_header": "N.Y. Real Prop. Law § 235-f(3), New York",
        "gold_text": RPL235F,
        "gold_answer": 'Yes, the roommate law reads that permission into the lease: "Any lease or rental agreement for residential premises entered into by one tenant shall be construed to permit occupancy by the tenant, immediate family of the tenant, one additional occupant, and dependent children of the occupant" [3]. Remember the condition that the tenant or the tenant\'s spouse occupies the premises as their primary residence.',
        "distractors": [
            ("N.Y. Real Prop. Law § 235-b(1), New York", RPL235B),
            ("N.Y. Real Prop. Law § 227, New York", RPL227),
        ],
        "refusal_type": "evidence_removed",
        "ablated_text": "Any lease or rental agreement for residential premises entered into by one tenant shall be construed in accordance with the occupancy provisions of such lease or rental agreement and any rules lawfully promulgated thereunder.",
        "gold_pos": 3,
        "decisive": "immediate family of the tenant, one additional occupant",
    },
    {
        "id": "ny-gol-7108-deposit-cap",
        "case_id": "N.Y. Gen. Oblig. Law § 7-108(1-a)(a)",
        "question": "For a New York apartment covered by the statutory cap, what is the maximum a landlord can collect from a tenant as a security deposit or advance rent?",
        "gold_header": "N.Y. Gen. Oblig. Law § 7-108(1-a)(a), New York",
        "gold_text": GOL7108A,
        "gold_answer": 'The cap is one month: "No deposit or advance shall exceed the amount of one month\u2019s rent" [2]. If you were asked for more, point the landlord to the cap in writing and ask for the excess back before you move in.',
        "distractors": [
            ("N.Y. Gen. Oblig. Law § 5-905, New York", GOL5905),
            ("N.Y. Real Prop. Law § 226-c(b), New York", RPL226CB),
        ],
        "refusal_type": "same_jurisdiction",
        "replacement_distractor": ("N.Y. Real Prop. Law § 226-c(b), New York", RPL226CB),
        "gold_pos": 2,
        "decisive": "exceed the amount of one month",
    },
    {
        "id": "ny-gol-5905-autorenew",
        "case_id": "N.Y. Gen. Oblig. Law § 5-905",
        "question": "A New York lease says it automatically renews unless the tenant gives notice they are leaving. What must the landlord do before that automatic-renewal clause is operative?",
        "gold_header": "N.Y. Gen. Oblig. Law § 5-905, New York",
        "gold_text": GOL5905,
        "gold_answer": 'The landlord must send a specific reminder first: the clause is not operative "unless the lessor, at least fifteen days and not more than thirty days previous to the time specified for the furnishing of such notice to him, shall give to the tenant written notice, served personally or by registered or certified mail" [1]. If you never received that written reminder, say so in writing before relying on the clause.',
        "distractors": [
            ("N.Y. Gen. Oblig. Law § 7-108(1-a)(a), New York", GOL7108A),
            ("N.Y. Real Prop. Law § 227-b(1), New York", RPL227B),
        ],
        "refusal_type": "same_jurisdiction",
        "replacement_distractor": ("N.Y. Gen. Oblig. Law § 7-108(1-a)(a), New York", GOL7108A),
        "gold_pos": 1,
        "decisive": "at least fifteen days and not more than thirty days",
    },
    {
        "id": "ny-cplr-3215-default-dismissal",
        "case_id": "N.Y. CPLR § 3215(c)",
        "question": "In a New York civil action, the defendant defaults. What happens if the plaintiff waits too long to move for a default judgment?",
        "gold_header": "N.Y. CPLR § 3215(c), New York",
        "gold_text": CPLR3215,
        "gold_answer": 'The claim dies: "If the plaintiff fails to take proceedings for the entry of judgment within one year after the default, the court shall not enter judgment but shall dismiss the complaint as abandoned, without costs" [3]. Calendar the one-year deadline the day the default is noted.',
        "distractors": [
            ("N.Y. CPLR § 5513(a), New York", CPLR5513),
            ("N.Y. CPLR § 306-b, New York", CPLR306B),
        ],
        "refusal_type": "evidence_removed",
        "ablated_text": "If the plaintiff fails to take proceedings for the entry of judgment within the period allowed by law after the default, the court may decline to enter judgment upon a showing of sufficient cause by any party.",
        "gold_pos": 3,
        "decisive": "within one year after the default",
    },
    {
        "id": "ny-cplr-5513-appeal",
        "case_id": "N.Y. CPLR § 5513(a)",
        "question": "After being served with a New York judgment and written notice of its entry, how long does a party have to appeal as of right?",
        "gold_header": "N.Y. CPLR § 5513(a), New York",
        "gold_text": CPLR5513,
        "gold_answer": 'The clock is short: "An appeal as of right must be taken within thirty days after service by a party upon the appellant of a copy of the judgment or order appealed from and written notice of its entry" [1]. Note the separate rule when the appellant itself served the judgment and notice of entry.',
        "distractors": [
            ("N.Y. CPLR § 306-b, New York", CPLR306B),
            ("N.Y. CPLR § 3215(c), New York", CPLR3215),
        ],
        "refusal_type": "evidence_removed",
        "ablated_text": "An appeal as of right must be taken within the period permitted by the appellate division after service by a party upon the appellant of a copy of the judgment or order appealed from and written notice of its entry.",
        "gold_pos": 1,
        "decisive": "must be taken within thirty days after service",
    },
    {
        "id": "ny-cplr-306b-service",
        "case_id": "N.Y. CPLR § 306-b",
        "question": "In a New York civil action, how long after filing does the plaintiff have to serve the summons and complaint on the defendant?",
        "gold_header": "N.Y. CPLR § 306-b, New York",
        "gold_text": CPLR306B,
        "gold_answer": 'The general rule is 120 days: service "shall be made within one hundred twenty days after the filing of the summons and complaint, summons with notice, third-party summons and complaint, or petition" [3]. If your statute of limitations is four months or less, serve before it expires instead.',
        "distractors": [
            ("N.Y. CPLR § 5513(a), New York", CPLR5513),
            ("N.Y. CPLR § 3215(c), New York", CPLR3215),
        ],
        "refusal_type": "same_jurisdiction",
        "replacement_distractor": ("N.Y. CPLR § 3215(c), New York", CPLR3215),
        "gold_pos": 3,
        "decisive": "one hundred twenty days after the filing",
    },
    {
        "id": "ny-cca-1801-small-claims",
        "case_id": "N.Y. City Civ. Ct. Act § 1801",
        "question": "In New York City's small claims court, what is the largest money-only claim a person can bring, excluding interest and costs?",
        "gold_header": "N.Y. City Civ. Ct. Act § 1801, New York",
        "gold_text": CCA1801,
        "gold_answer": 'The ceiling is $10,000: small claims covers "any cause of action for money only not in excess of ten thousand dollars exclusive of interest and costs" [2]. Add up your principal before filing so you know you are under the limit.',
        "distractors": [
            ("N.Y. CPLR § 5513(a), New York", CPLR5513),
            ("N.Y. CPLR § 306-b, New York", CPLR306B),
        ],
        "refusal_type": "evidence_removed",
        "ablated_text": "The term \u201csmall claim\u201d or \u201csmall claims\u201d as used in this act shall mean and include any cause of action for money only within the monetary limits established for the small claims part of the court, exclusive of interest and costs.",
        "gold_pos": 2,
        "decisive": "not in excess of ten thousand dollars",
    },
    {
        "id": "ny-rpapl-735-mailing",
        "case_id": "N.Y. RPAPL § 735(2)",
        "question": "After serving a New York notice of petition by delivering it to a person of suitable age at the premises, or by affixing or placing it there, what mailing must follow and how soon?",
        "gold_header": "N.Y. Real Prop. Actions & Proc. Law § 735(2), New York",
        "gold_text": RPAPL735M,
        "gold_answer": "The mailing is mandatory and immediate: \"within one day after such delivering to such suitable person or such affixing or placement, by mailing to the respondent both by registered or certified mail and by regular first class mail\" [1]. Do the mailing within that one-day window and keep the certified-mail receipt as proof.",
        "distractors": [
            ("N.Y. Real Prop. Actions & Proc. Law § 733(1), New York", RPAPL733),
            ("N.Y. Real Prop. Actions & Proc. Law § 749(2)(a), New York", RPAPL749),
        ],
        "refusal_type": "evidence_removed",
        "ablated_text": "and in addition, within such time as may be permitted by law after such delivering to such suitable person or such affixing or placement, by mailing to the respondent in such manner as may be provided by rule.",
        "gold_pos": 1,
        "decisive": "within one day after such delivering",
    },
    {
        "id": "ny-rpapl-745-rent-deposit",
        "case_id": "N.Y. RPAPL § 745(2)(a)",
        "question": "While a New York nonpayment case is pending, can the court require the tenant to deposit accruing rent or use and occupancy with the court?",
        "gold_header": "N.Y. Real Prop. Actions & Proc. Law § 745(2)(a), New York",
        "gold_text": RPAPL745D,
        "gold_answer": "Yes, it is within the court's equitable power: \"the court may, upon consideration of the equities, direct that the respondent, upon a motion on notice made by the petitioner, deposit with the court sums of rent or use and occupancy that shall accrue subsequent to the date of the court's order\" [2]. If the court orders it, budget for those deposits while the case is pending.",
        "distractors": [
            ("N.Y. Real Prop. Actions & Proc. Law § 711(2), New York", RPAPL711),
            ("N.Y. Real Prop. Actions & Proc. Law § 733(1), New York", RPAPL733),
        ],
        "refusal_type": "same_jurisdiction",
        "replacement_distractor": ("N.Y. Real Prop. Actions & Proc. Law § 749(2)(a), New York", RPAPL749),
        "gold_pos": 2,
        "decisive": "deposit with the court sums of rent or use and occupancy",
    },
    {
        "id": "ny-rpapl-753-cure-stay",
        "case_id": "N.Y. RPAPL § 753(4)",
        "question": "In a New York holdover proceeding based on a claimed lease violation, what cure opportunity does the statute give the tenant before the warrant of eviction issues?",
        "gold_header": "N.Y. Real Prop. Actions & Proc. Law § 753(4), New York",
        "gold_text": RPAPL753CURE,
        "gold_answer": "The tenant gets a fixed cure window: \"the court shall grant a thirty day stay of issuance of the warrant, during which time the respondent may correct such breach\" [3]. Use those thirty days to actually fix the violation and document the correction for the court.",
        "distractors": [
            ("N.Y. Real Prop. Actions & Proc. Law § 733(1), New York", RPAPL733),
            ("N.Y. Real Prop. Actions & Proc. Law § 749(2)(a), New York", RPAPL749),
        ],
        "refusal_type": "evidence_removed",
        "ablated_text": "In the event that such proceeding is based upon a claim that the tenant or lessee has breached a provision of the lease, the court shall grant a stay of issuance of the warrant for such period as the court deems appropriate.",
        "gold_pos": 3,
        "decisive": "thirty day stay of issuance of the warrant",
    },
    {
        "id": "ny-cplr-2214-motion-notice",
        "case_id": "N.Y. CPLR § 2214(b)",
        "question": "Under New York practice, how far ahead of the hearing must a notice of motion and supporting affidavits be served, and when are answering affidavits due?",
        "gold_header": "N.Y. CPLR § 2214(b), New York",
        "gold_text": CPLR2214B,
        "gold_answer": "The moving papers need a full week: \"A notice of motion and supporting affidavits shall be served at least eight days before the time at which the motion is noticed to be heard. Answering affidavits shall be served at least two days before such time\" [1]. Calendar both dates when you get the motion.",
        "distractors": [
            ("N.Y. CPLR § 5513(a), New York", CPLR5513),
            ("N.Y. CPLR § 5015(a)(1), New York", CPLR5015A1),
        ],
        "refusal_type": "same_jurisdiction",
        "replacement_distractor": ("N.Y. CPLR § 306-b, New York", CPLR306B),
        "gold_pos": 1,
        "decisive": "served at least eight days before the time at which the motion is noticed to be heard",
    },
    {
        "id": "ny-cplr-5015-relief-default",
        "case_id": "N.Y. CPLR § 5015(a)(1)",
        "question": "A New York defendant was defaulted and wants to vacate the judgment for excusable default. What is the outside time limit for that motion?",
        "gold_header": "N.Y. CPLR § 5015(a)(1), New York",
        "gold_text": CPLR5015A1,
        "gold_answer": "The motion must come quickly: relief on grounds of \"excusable default, if such motion is made within one year after service of a copy of the judgment or order with written notice of its entry upon the moving party\" [2]. If you were defaulted, calendar that one-year limit immediately.",
        "distractors": [
            ("N.Y. CPLR § 3215(c), New York", CPLR3215),
            ("N.Y. CPLR § 2214(b), New York", CPLR2214B),
        ],
        "refusal_type": "evidence_removed",
        "ablated_text": "excusable default, if such motion is made within the period allowed by law after service of a copy of the judgment or order with written notice of its entry upon the moving party, or, if the moving party has entered the judgment or order, within such period as the court may allow.",
        "gold_pos": 2,
        "decisive": "excusable default, if such motion is made within one year",
    },
    {
        "id": "ny-cplr-3212-sj-deadline",
        "case_id": "N.Y. CPLR § 3212(a)",
        "question": "In a New York action where the court sets no earlier date, how long after the note of issue is filed does a party have to move for summary judgment?",
        "gold_header": "N.Y. CPLR § 3212(a), New York",
        "gold_text": CPLR3212A,
        "gold_answer": "The default deadline is 120 days: \"If no such date is set by the court, such motion shall be made no later than one hundred twenty days after the filing of the note of issue, except with leave of court on good cause shown\" [3]. Do not count on getting leave — calendar the 120-day date when the note of issue is filed.",
        "distractors": [
            ("N.Y. CPLR § 5513(a), New York", CPLR5513),
            ("N.Y. CPLR § 2214(b), New York", CPLR2214B),
        ],
        "refusal_type": "same_jurisdiction",
        "replacement_distractor": ("N.Y. CPLR § 306-b, New York", CPLR306B),
        "gold_pos": 3,
        "decisive": "one hundred twenty days after the filing of the note of issue",
    },
    {
        "id": "ny-cplr-308-substituted",
        "case_id": "N.Y. CPLR § 308(2)",
        "question": "How is substituted service on a natural person made under New York practice?",
        "gold_header": "N.Y. CPLR § 308(2), New York",
        "gold_text": CPLR308_2,
        "gold_answer": "It is a two-step method: \"by delivering the summons within the state to a person of suitable age and discretion at the actual place of business, dwelling place or usual place of abode of the person to be served and by either mailing the summons to the person to be served at his or her last known residence\" [1]. Have the process server complete both the delivery and the mailing, and file the affidavit of service promptly.",
        "distractors": [
            ("N.Y. CPLR § 306-b, New York", CPLR306B),
            ("N.Y. CPLR § 5513(a), New York", CPLR5513),
        ],
        "refusal_type": "evidence_removed",
        "ablated_text": "by delivering the summons within the state to a person at a location associated with the person to be served, and by such additional steps as may be permitted by rule or court order.",
        "gold_pos": 1,
        "decisive": "person of suitable age and discretion at the actual place of business, dwelling place or usual place of abode",
    },
    {
        "id": "ny-gol-7103-trust",
        "case_id": "N.Y. Gen. Oblig. Law § 7-103(1)",
        "question": "In New York, when a landlord takes a security deposit or advance from a tenant, whose money is it and how must the landlord hold it?",
        "gold_header": "N.Y. Gen. Oblig. Law § 7-103(1), New York",
        "gold_text": GOL7103,
        "gold_answer": "It stays the tenant's money: the deposit \"shall be held in trust by the person with whom such deposit or advance shall be made and shall not be mingled with the personal moneys or become an asset of the person receiving the same\" [2]. If a landlord treats your deposit as its own funds, cite this in writing when demanding its return.",
        "distractors": [
            ("N.Y. Gen. Oblig. Law § 7-108(1-a)(a), New York", GOL7108A),
            ("N.Y. Real Prop. Law § 235-e, New York", RPL235E),
        ],
        "refusal_type": "same_jurisdiction",
        "replacement_distractor": ("N.Y. Gen. Oblig. Law § 5-905, New York", GOL5905),
        "gold_pos": 2,
        "decisive": "held in trust by the person with whom such deposit",
    },
    {
        "id": "ny-rpl-231c-unreasonable-rent",
        "case_id": "N.Y. Real Prop. Law § 231-c",
        "question": "Under New York's good-cause eviction law, when is a proposed rent increase presumptively unreasonable?",
        "gold_header": "N.Y. Real Prop. Law § 231-c, New York",
        "gold_text": RPL231C,
        "gold_answer": "There is a numeric threshold: \"A rent increase is presumptively unreasonable if the increase from the prior rent is greater than the lower of: (a) 5 percent plus the annual percentage change in the consumer price index\" or a flat ten percent [3]. Compare the proposed increase against both prongs before assuming it is lawful.",
        "distractors": [
            ("N.Y. Real Prop. Law § 226-c(b), New York", RPL226CB),
            ("N.Y. Real Prop. Law § 235-b(1), New York", RPL235B),
        ],
        "refusal_type": "same_jurisdiction",
        "replacement_distractor": ("N.Y. Real Prop. Law § 226-c(b), New York", RPL226CB),
        "gold_pos": 3,
        "decisive": "greater than the lower of: (a) 5 percent plus",
    },
    {
        "id": "ny-rpl-235e-receipt",
        "case_id": "N.Y. Real Prop. Law § 235-e",
        "question": "A New York tenant pays rent in cash. What must the landlord, or an authorized agent, do on receiving that payment?",
        "gold_header": "N.Y. Real Prop. Law § 235-e(a), New York",
        "gold_text": RPL235E,
        "gold_answer": "A written receipt is mandatory: \"it shall be the duty of the lessor, or any agent of the lessor authorized to receive rent, to provide the lessee with a written receipt\" [2]. Pay by cash only if you get that receipt on the spot, and keep it with your records.",
        "distractors": [
            ("N.Y. Real Prop. Law § 235-b(1), New York", RPL235B),
            ("N.Y. Real Prop. Law § 235-f(3), New York", RPL235F),
        ],
        "refusal_type": "evidence_removed",
        "ablated_text": "Upon the receipt of the payment of rent for residential premises in the form of cash, or any instrument other than the personal check of the lessee, it shall be the duty of the lessor, or any agent of the lessor authorized to receive rent, to provide the lessee with such documentation as may be customary.",
        "gold_pos": 2,
        "decisive": "to provide the lessee with a written receipt",
    },
    {
        "id": "ny-rpl-236-deceased-lease",
        "case_id": "N.Y. Real Prop. Law § 236",
        "question": "A New York residential tenant dies. What can the tenant's executor, administrator, or legal representative ask the landlord for?",
        "gold_header": "N.Y. Real Prop. Law § 236, New York",
        "gold_text": RPL236,
        "gold_answer": "They can ask for a successor: the representative \"may request the landlord thereunder to consent to the assignment of such a lease, or to the subletting of the premises demised thereby\", and the request must include \"the written consent thereto of any co-tenant or guarantor of such lease\" [3]. Send the request in writing with all required consents attached.",
        "distractors": [
            ("N.Y. Real Prop. Law § 227, New York", RPL227),
            ("N.Y. Real Prop. Law § 227-b(1), New York", RPL227B),
        ],
        "refusal_type": "same_jurisdiction",
        "replacement_distractor": ("N.Y. Real Prop. Law § 227-b(1), New York", RPL227B),
        "gold_pos": 3,
        "decisive": "to consent to the assignment of such a lease",
    },
    {
        "id": "ny-rpapl-749b-companion",
        "case_id": "N.Y. RPAPL § 749(2)(b)",
        "question": "Before executing a New York eviction warrant, what must the officer check for at the property, and with whom must they coordinate?",
        "gold_header": "N.Y. Real Prop. Actions & Proc. Law § 749(2)(b), New York",
        "gold_text": RPAPL749B,
        "gold_answer": "Pets are protected in the process: \"Such officer shall check such property for the presence of a companion animal prior to executing such warrant and coordinate with such person or persons to be evicted or dispossessed to provide for the safe and proper care of such companion animal or animals\" [2]. If you have a pet, tell the officer immediately and arrange for the animal's care in advance.",
        "distractors": [
            ("N.Y. Real Prop. Actions & Proc. Law § 711(2), New York", RPAPL711),
            ("N.Y. Real Prop. Actions & Proc. Law § 733(1), New York", RPAPL733),
        ],
        "refusal_type": "evidence_removed",
        "ablated_text": "Such officer shall conduct such inspection of the property as may be appropriate prior to executing such warrant and shall coordinate with such person or persons to be evicted or dispossessed as may be practicable.",
        "gold_pos": 2,
        "decisive": "check such property for the presence of a companion animal",
    },
    {
        "id": "ny-rpl-227c2a-notice",
        "case_id": "N.Y. Real Prop. Law § 227-c(2)(a)",
        "question": "How does a qualifying New York domestic-violence tenant actually terminate the lease under the statute — by what notice, and with what minimum lead time?",
        "gold_header": "N.Y. Real Prop. Law § 227-c(2)(a), New York",
        "gold_text": RPL227C2A,
        "gold_answer": "It is done by written notice with a floor on the termination date: termination is by \"notice in writing delivered to the lessor or owner of the premises occupied by such person, or to the lessor's or owner's agent, and to any co-tenants of such lessee or tenant other than the perpetrator of domestic violence.\" and \"The notice shall specify the termination date which shall be no earlier than thirty days after such notice is delivered\" [1]. Serve the written notice on everyone required, and set the termination date at least thirty days out.",
        "distractors": [
            ("N.Y. Real Prop. Law § 227-b(1), New York", RPL227B),
            ("N.Y. Real Prop. Law § 235-f(3), New York", RPL235F),
        ],
        "refusal_type": "same_jurisdiction",
        "replacement_distractor": ("N.Y. Real Prop. Law § 227, New York", RPL227),
        "gold_pos": 1,
        "decisive": "no earlier than thirty days after such notice is delivered",
    },
    {
        "id": "ny-cplr-308-personal",
        "case_id": "N.Y. CPLR § 308(1)",
        "question": "How is personal service on a natural person made in New York?",
        "gold_header": "N.Y. CPLR § 308(1), New York",
        "gold_text": CPLR308_1,
        "gold_answer": "Hand delivery to the person: \"Personal service upon a natural person shall be made by any of the following methods: 1. by delivering the summons within the state to the person to be served\" [2]. Have the process server document the date, time, and exact words of delivery in the affidavit of service.",
        "distractors": [
            ("N.Y. CPLR § 2214(b), New York", CPLR2214B),
            ("N.Y. CPLR § 306-b, New York", CPLR306B),
        ],
        "refusal_type": "same_jurisdiction",
        "replacement_distractor": ("N.Y. CPLR § 5513(a), New York", CPLR5513),
        "gold_pos": 2,
        "decisive": "by delivering the summons within the state to the person to be served",
    },
    {
        "id": "ny-cplr-3215a-clerk",
        "case_id": "N.Y. CPLR § 3215(a)",
        "question": "In a New York action for a sum certain, the defendant defaults. To whom can the plaintiff apply to enter a default judgment, and within how long?",
        "gold_header": "N.Y. CPLR § 3215(a), New York",
        "gold_text": CPLR3215A,
        "gold_answer": "The clerk, within a year: where \"the plaintiff's claim is for a sum certain or for a sum which can by computation be made certain, application may be made to the clerk within one year after the default\" [3]. Assemble the requisite proof and get the application to the clerk well inside that window.",
        "question_note": "",
        "distractors": [
            ("N.Y. CPLR § 5513(a), New York", CPLR5513),
            ("N.Y. CPLR § 5015(a)(1), New York", CPLR5015A1),
        ],
        "refusal_type": "evidence_removed",
        "ablated_text": "If the plaintiff's claim is for a sum certain or for a sum which can by computation be made certain, application may be made to the clerk after the default.",
        "gold_pos": 3,
        "decisive": "application may be made to the clerk within one year",
    },
]


def _render_user(question: str, passages) -> str:
    blocks = [f"[{i}] ({hdr})\n{txt}" for i, (hdr, txt) in enumerate(passages, start=1)]
    return f"Question: {question}\n\nPassages:\n\n" + "\n\n".join(blocks)


def build_rows():
    rows = []
    for sc in SCENARIOS:
        pos = sc["gold_pos"]
        d1, d2 = sc["distractors"]
        ordered = [d1, d2]
        ordered.insert(pos - 1, (sc["gold_header"], sc["gold_text"]))
        rows.append({
            "messages": [
                {"role": "system", "content": SYSTEM_PROMPT},
                {"role": "user", "content": _render_user(sc["question"], ordered)},
                {"role": "assistant", "content": sc["gold_answer"]},
            ],
            "meta": {
                "item_id": f"{sc['id']}-ans", "case_id": sc["case_id"], "jurisdiction": "New York",
                "split": "ood_test", "kind": "answer", "gold_index": pos,
                "style": "grounded", "variant": "ood_answer",
            },
        })
        ref_passages = list(ordered)
        if sc["refusal_type"] == "evidence_removed":
            ref_passages[pos - 1] = (sc["gold_header"], sc["ablated_text"])
        else:
            ref_passages[pos - 1] = sc["replacement_distractor"]
        rows.append({
            "messages": [
                {"role": "system", "content": SYSTEM_PROMPT},
                {"role": "user", "content": _render_user(sc["question"], ref_passages)},
                {"role": "assistant", "content": REFUSAL},
            ],
            "meta": {
                "item_id": f"{sc['id']}-ref", "case_id": sc["case_id"], "jurisdiction": "New York",
                "split": "ood_test", "kind": "refusal", "gold_index": pos,
                "style": "grounded", "variant": f"ood_{sc['refusal_type']}",
            },
        })
    return rows


def _raw_sources_check() -> None:
    """Every passage used in a scenario must be a verbatim span of a raw source."""
    used = set()
    for sc in SCENARIOS:
        used.add(sc["gold_text"])
        for _h, t in sc["distractors"]:
            used.add(t)
        if sc.get("replacement_distractor"):
            used.add(sc["replacement_distractor"][1])
    corpus = "\n".join(_norm(p.read_text()) for p in sorted(RAW.glob("*.md")))
    for t in used:
        assert t in corpus, f"passage not verbatim in raw sources: {t[:60]!r}"


def main(argv=None) -> int:
    import argparse
    import statistics

    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out", default="./data/ood_ny60.jsonl",
                        help="output JSONL path (default ./data/ood_ny60.jsonl)")
    parser.add_argument("--prompt-md", default=None,
                        help="optional path for a one-shot markdown transcript of the pack")
    args = parser.parse_args(argv)

    rows = build_rows()
    _raw_sources_check()
    for sc in SCENARIOS:
        assert sc["decisive"] in sc["gold_text"], f"{sc['id']}: decisive fact missing from gold"
    print("decisive facts present in all gold passages")
    for sc in SCENARIOS:
        for row in rows:
            if row["meta"]["item_id"] == f"{sc['id']}-ref":
                passages = row["messages"][1]["content"].split("Passages:")[1]
                assert sc["decisive"] not in passages, f"{sc['id']}-ref still answers"
    print("refusal rows: decisive facts absent from all refusal passages")

    out = Path(args.out)
    out.parent.mkdir(parents=True, exist_ok=True)
    with open(out, "w") as fh:
        for r in rows:
            fh.write(json.dumps(r, ensure_ascii=False) + "\n")

    if args.prompt_md:
        md = [f"# NY OOD test (partner pattern) - answer each item, output JSONL: {{\"id\": ..., \"answer\": ...}}",
              f"System contract: {SYSTEM_PROMPT}", ""]
        for row in rows:
            md.append(f"## {row['meta']['item_id']}\n{row['messages'][1]['content']}")
        Path(args.prompt_md).write_text("\n\n".join(md) + "\n")

    n_ans = sum(1 for r in rows if r["meta"]["kind"] == "answer")
    variants = {}
    for r in rows:
        variants[r["meta"]["variant"]] = variants.get(r["meta"]["variant"], 0) + 1
    positions = sorted(r["meta"]["gold_index"] for r in rows if r["meta"]["kind"] == "answer")
    words = [len(t.split()) for sc in SCENARIOS for t in [sc["gold_text"]] + [d[1] for d in sc["distractors"]]]
    print(f"wrote {len(rows)} rows ({n_ans} answer / {len(rows)-n_ans} refusal), variants {variants}")
    print(f"gold_index positions: {positions}")
    print(f"passage words: median {statistics.median(words):.0f}, max {max(words)}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
