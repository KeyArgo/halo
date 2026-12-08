# Colorado quote-and-cite data builder

Builds quote-and-cite or refuse supervision rows from Colorado court opinions.
The package uses the stdlib plus `requests`, and runs on Python 3.11.

## Steps

1. `passages.py` searches the legal API, fetches each Colorado caselaw case
   once (JSON cache), chunks the opinion text, and writes `passages.jsonl`.
2. `split.py` assigns each case to train, test (15%) or the deny-list using a
   stable sha256 bucket, and writes `split.json`.
3. `items.py` builds four-passage items (one gold, three distractors), asks a
   teacher model for a question and a grounded answer, adds refusal variants,
   and writes `rows.jsonl` and `rows_test.jsonl`.
4. `check.py` verifies every answer: citation range, quoted spans, and exact
   quote matching against every cited passage.

## Commands

```bash
python -m entry.colorado_data.passages \
  --seeds entry/colorado_data/seeds.txt --per-seed 8 --out out
python -m entry.colorado_data.split \
  --passages out/passages.jsonl --out out
python -m entry.colorado_data.items \
  --passages out/passages.jsonl --split out/split.json \
  --n 200 --refusal-ratio 0.25 --out out/rows.jsonl
python -m entry.colorado_data.check --rows out/rows.jsonl
pytest entry/colorado_data/tests
```

`--n` caps the number of gold items sampled across both splits, and
`--refusal-ratio` turns a deterministic share of them into refusal rows.
Use `--dry-run` on `items.py` to test the whole pipeline without a network or
teacher model. It quotes the first sentence of the gold passage.

## Environment

- `LEGAL_API`: API root, default `http://10.0.0.156:5056`.
- `GEN_BASE_URL`, `GEN_MODEL`, `GEN_API_KEY`: OpenAI-compatible teacher.
- `HALO_SYSTEM`, `HALO_REFUSAL`: override the system prompt and refusal text.

## Files that stay out of git

`passages.jsonl`, `rows*.jsonl`, `cache/` and `out/` are generated data. Never
commit them, and never commit anything under a cache directory. The tiny
made-up fixtures in `tests/fixtures/` are the only JSONL files that belong in
the repository.
