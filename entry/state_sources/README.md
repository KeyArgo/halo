# Public state legal-source scraper

A small, polite scraper for public state legislature and judicial-branch pages.
It writes one JSONL row per HTML section when the page marks sections, otherwise
one row per page.

## Rows

```json
{"state": "CO", "source_url": "https://...", "title": "...", "section": "38-12-101", "text": "..."}
```

`section` is empty on a whole-page row. The scraper removes `script`, `style`,
`nav`, `footer` and ARIA landmark noise before extracting text.

## Sources

`sources.yaml` lists official seed URLs per state for landlord-tenant statutes,
rules of civil procedure, and court self-help pages (eviction, small claims, fee
waivers). Every entry has `verify: true`: a human must check the URL before a
real run. Replace the contact placeholder in the file too.

## Use

```bash
python -m entry.state_sources.scrape \
  --sources entry/state_sources/sources.yaml \
  --out rows.jsonl --state CO --limit 5

python -m entry.state_sources.scrape \
  --sources entry/state_sources/sources.yaml \
  --out rows.jsonl --dry-run
```

`--dry-run` prints the plan and never opens a connection. `--state` is repeatable
or comma-separated. `--limit` caps the number of seed URLs.

The fetcher waits at least one second per host, obeys `robots.txt`, sends a
User-Agent containing the configured contact, and caches every response under
`--cache-dir` (default from `sources.yaml`). Delete the cache to refetch.

## CourtListener helper

```bash
export COURTLISTENER_TOKEN=...   # never put the token in the command line
python -m entry.state_sources.courtlistener \
  --state CO --query "security deposit" \
  --token-env COURTLISTENER_TOKEN --out opinions.jsonl
```

The helper calls the public REST v4 search API, follows `next` pages, and writes
the same row shape plus `query`, `court`, `date_filed` and `docket_number`. It
never prints or stores the token.

## Tests

```bash
python -m pytest entry/state_sources/tests
```

The tests use saved HTML and JSON fixtures and never touch the network.

## Dependencies

`requests`, `PyYAML` and `beautifulsoup4` (see `requirements.txt`); `pytest` to
run the tests.
