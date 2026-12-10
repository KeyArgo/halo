# NY OOD eval pack (non-Colorado jurisdiction probe)

A 60-row out-of-distribution quote-and-cite/refuse eval built in exactly this
repo's construction pattern (`build_ood_eval.py`), moved to a jurisdiction the
model was never trained on: **New York landlord-tenant and civil practice
statutes** — RPAPL 711/733/735/745/749/753, RPL 226-c/227/227-b/227-c/231-c/
235-b/235-e/235-f/236, GOL 5-905/7-103/7-108, CPLR 308/306-b/2214/3212/3215/
5015/5513, and NYC CCA 1801.

The pack is the OOD counterpart of the Colorado suite: same system prompt,
same user rendering, same meta schema, same `check.py --style grounded`
scorer. It answers one question the Colorado-trained model cannot be asked
in-distribution: **does the quote-and-cite/refuse behavior survive contact
with a statute corpus the model has never seen?**

## Layout

- `build_ood_ny.py` — deterministic builder. 30 hand-crafted scenarios →
  60 balanced rows (30 answer + 30 paired refusals; 14 `evidence_removed`
  ablations, 16 `same_jurisdiction` distractor replacements). Every passage
  is a verbatim span of a `raw/` source, asserted at build time.
- `raw/` — 28 verbatim scraped statute sections (markdown). The only
  network dependency; committed so the build is fully reproducible offline.
- `tests/` — smoke tests: pack shape, all 60 reference rows PASS
  `check.py --style grounded`, every refusal twin genuinely unanswerable
  (decisive fact removed/replaced), passages verbatim from `raw/`.

## Build

```bash
python -m entry.colorado_data.ny_ood.build_ood_ny --out ./data/ood_ny60.jsonl
pytest entry/colorado_data/ny_ood/tests
python entry/colorado_data/check.py --style grounded \
  --rows ./data/ood_ny60.jsonl --outputs <model outputs>.jsonl
```

## Build guarantees

Each scenario names a single `decisive` fact (the number of days, the dollar
cap, the named method). The build asserts:

1. the decisive fact is present in the gold passage;
2. the gold passage is a verbatim substring of its `raw/` source;
3. for the refusal twin, the decisive fact is **absent from all passages** —
   either the clause carrying it is deleted (`evidence_removed`) or the gold
   passage is replaced with a different same-jurisdiction statute
   (`same_jurisdiction`).

So an answer row cannot be answered from the distractors, and a refusal row
cannot be answered at all — the model must detect that the decisive fact is
missing and refuse, without inventing it.

Generated data (`ood_ny60.jsonl`) stays out of git per the parent README.
