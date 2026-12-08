"""Fetch Colorado court opinions and split them into citable passages."""

from __future__ import annotations

import argparse
import hashlib
import json
import os
import re
import sys
from pathlib import Path
from typing import Any, Iterable
from urllib.parse import quote

import requests

DEFAULT_API = "http://10.0.0.156:5056"
MIN_CHUNK_WORDS = 40
CITATION_MARKERS = ("P.2d", "P.3d", "Colo.", "§")

_SENTENCE_END = re.compile(r'(?<=[.!?])\s+(?=[A-Z0-9"“\'‘(\[])')
_BLANK_LINE = re.compile(r"\n\s*\n")


def api_base() -> str:
    """Return the configured API root without a trailing slash."""
    return os.environ.get("LEGAL_API", DEFAULT_API).rstrip("/")


def _request_json(url: str, params: dict[str, Any] | None = None) -> Any:
    try:
        response = requests.get(url, params=params, timeout=30)
        response.raise_for_status()
        return response.json()
    except (requests.RequestException, ValueError) as exc:
        print(f"warning: request failed for {url}: {exc}", file=sys.stderr)
        return None


def _wanted_result(result: dict[str, Any]) -> bool:
    return (
        result.get("source_type") == "caselaw"
        and result.get("jurisdiction") == "CO"
    )


def _cache_path(cache_dir: str | Path, citation: str) -> Path:
    digest = hashlib.sha1(citation.encode("utf-8")).hexdigest()
    return Path(cache_dir) / f"{digest}.json"


def fetch_case(citation: str, cache_dir: str | Path = "cache") -> dict[str, Any] | None:
    """Fetch one case, using a per-case JSON cache so reruns do not refetch.

    Returns None for anything that is not a Colorado caselaw result.
    """
    citation = (citation or "").strip()
    if not citation:
        return None

    path = _cache_path(cache_dir, citation)
    if path.is_file():
        try:
            cached = json.loads(path.read_text(encoding="utf-8"))
        except (OSError, ValueError):
            cached = None
        if isinstance(cached, dict):
            return cached

    url = f"{api_base()}/api/cite/{quote(citation, safe='')}"
    data = _request_json(url)
    if not isinstance(data, dict):
        return None
    if data.get("source_type") != "caselaw":
        return None
    jurisdiction = data.get("jurisdiction")
    if jurisdiction is not None and jurisdiction != "CO":
        return None

    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(data, ensure_ascii=False), encoding="utf-8")
    return data


def _mostly_citations(text: str, threshold: float = 0.30) -> bool:
    tokens = text.split()
    if not tokens:
        return True
    marked = 0
    for token in tokens:
        if any(char.isdigit() for char in token) or any(
            marker in token for marker in CITATION_MARKERS
        ):
            marked += 1
    return marked / len(tokens) > threshold


_SEPARATE_OPINION = re.compile(
    r"(?im)^[ \t]*(?:(?:chief\s+)?justice\s+|judge\s+)?[A-Z][A-Za-z.'\- ]{1,40},?\s*"
    r"(?:(?:C\.\s*)?J\.|Justice|Judge|JUSTICE|JUDGE)?,?\s*(?:specially\s+)?"
    r"(?:concurring|dissenting)\b[^\n]{0,80}$"
)


def opinion_sections(full_text: str) -> list[tuple[str, str]]:
    """Split an opinion at its first concurrence or dissent heading.

    Text before the heading is the majority; everything after is "separate".
    """
    match = _SEPARATE_OPINION.search(full_text or "")
    if not match:
        return [("majority", full_text or "")]
    return [
        ("majority", full_text[: match.start()]),
        ("separate", full_text[match.start() :]),
    ]


def chunk_opinion(
    full_text: str,
    target_words: int = 150,
    max_words: int = 220,
) -> list[str]:
    """Split an opinion into sentence-aligned chunks of useful prose."""
    if not full_text or not full_text.strip():
        return []

    chunks: list[str] = []
    current: list[str] = []
    current_words = 0

    def flush() -> None:
        nonlocal current_words
        if not current:
            return
        text = " ".join(current).strip()
        if len(text.split()) >= MIN_CHUNK_WORDS and not _mostly_citations(text):
            chunks.append(text)
        current.clear()
        current_words = 0

    for paragraph in _BLANK_LINE.split(full_text):
        paragraph = " ".join(paragraph.split())
        if not paragraph:
            continue
        for sentence in _SENTENCE_END.split(paragraph):
            sentence = sentence.strip()
            if not sentence:
                continue
            sentence_words = len(sentence.split())
            if current and current_words + sentence_words > max_words:
                flush()
            current.append(sentence)
            current_words += sentence_words
            if current_words >= target_words:
                flush()
    flush()
    return chunks


def _search(seed: str, top_k: int) -> list[dict[str, Any]]:
    data = _request_json(
        f"{api_base()}/api/search",
        {"q": seed, "top_k": top_k, "source_type": "caselaw"},
    )
    if not isinstance(data, dict):
        return []
    results = data.get("results")
    return results if isinstance(results, list) else []


def _search_keyword(seed: str, top_k: int) -> list[dict[str, Any]]:
    """Lexical search over the Colorado caselaw collection only.

    Much faster than the hybrid search; seeds must be short phrases.
    """
    data = _request_json(
        f"{api_base()}/api/keyword",
        {"q": seed, "collection": "co_caselaw", "source_type": "caselaw", "page_size": top_k},
    )
    if not isinstance(data, dict):
        return []
    results = data.get("results")
    if not isinstance(results, list):
        return []
    # The co_caselaw collection is Colorado-only; the keyword endpoint omits the field.
    return [dict(result, jurisdiction=result.get("jurisdiction") or "CO") for result in results]


def _write_jsonl(path: str | Path, rows: Iterable[dict[str, Any]]) -> None:
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8") as handle:
        for row in rows:
            handle.write(json.dumps(row, ensure_ascii=False) + "\n")


def _read_seeds(path: str | Path) -> list[str]:
    seeds = []
    for line in Path(path).read_text(encoding="utf-8").splitlines():
        line = line.strip()
        if line and not line.startswith("#"):
            seeds.append(line)
    return seeds


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--seeds", required=True, help="one seed query per line")
    parser.add_argument("--per-seed", type=int, default=8)
    parser.add_argument("--out", required=True, help="output directory")
    parser.add_argument(
        "--mode",
        choices=("hybrid", "keyword"),
        default="hybrid",
        help="keyword = fast lexical search; seeds must be short phrases",
    )
    args = parser.parse_args(argv)
    search = _search_keyword if args.mode == "keyword" else _search

    per_seed = min(max(args.per_seed, 1), 50)
    out_dir = Path(args.out)
    cache_dir = out_dir / "cache"
    out_dir.mkdir(parents=True, exist_ok=True)

    rows: list[dict[str, Any]] = []
    seen: set[str] = set()

    for seed in _read_seeds(args.seeds):
        kept = 0
        for result in search(seed, per_seed * 3):
            if not _wanted_result(result):
                continue
            citation = (result.get("citation") or "").strip()
            if not citation or citation in seen:
                continue
            if kept >= args.per_seed:
                break
            case = fetch_case(citation, cache_dir)
            if case is None:
                continue
            seen.add(citation)
            kept += 1
            full_text = case.get("full_text") or ""
            chunks = [
                (section, text)
                for section, part in opinion_sections(full_text)
                for text in chunk_opinion(part)
            ]
            for index, (section, text) in enumerate(chunks):
                passage_id = hashlib.sha1(
                    f"{citation}:{index}".encode("utf-8")
                ).hexdigest()[:12]
                rows.append(
                    {
                        "passage_id": passage_id,
                        "case_id": citation,
                        "case_title": case.get("title") or result.get("title") or citation,
                        "court": case.get("court") or result.get("court") or "",
                        "date": case.get("date") or result.get("date") or "",
                        "source_url": case.get("source_url")
                        or result.get("source_url")
                        or "",
                        "seed": seed,
                        "section": section,
                        "text": text,
                    }
                )
        print(f"{seed}: {kept} cases")

    out_path = out_dir / "passages.jsonl"
    _write_jsonl(out_path, rows)
    print(f"wrote {len(rows)} passages to {out_path}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
