"""Search public CourtListener opinions and write them as JSONL.

The token is read from an environment variable named on the command line. It is
never written to disk, printed, or baked into this file.
"""

from __future__ import annotations

import argparse
import os
import sys
from collections.abc import Iterable, Iterator
from typing import Any
from urllib.parse import urljoin

import requests
from bs4 import BeautifulSoup

try:
    from .scrape import HostThrottle, default_user_agent, write_jsonl
except ImportError:  # pragma: no cover - direct script execution
    from scrape import HostThrottle, default_user_agent, write_jsonl

API_ROOT = "https://www.courtlistener.com/api/rest/v4/search/"
SITE_ROOT = "https://www.courtlistener.com"
STATE_COURTS = {
    "CO": ["colo", "coloctapp"],
}


class CourtListenerError(RuntimeError):
    """A search request failed or could not be understood."""


def _first(item: dict[str, Any], *keys: str) -> Any:
    for key in keys:
        value = item.get(key)
        if value not in (None, ""):
            return value
    return ""


def _snippet_text(value: Any) -> str:
    if not value:
        return ""
    return BeautifulSoup(str(value), "html.parser").get_text(" ", strip=True)


def _absolute_url(value: Any) -> str:
    url = str(value or "")
    if not url:
        return ""
    return url if url.startswith(("http://", "https://")) else urljoin(SITE_ROOT, url)


def result_to_row(
    result: dict[str, Any],
    state: str,
    query: str,
) -> dict[str, str]:
    """Map one CourtListener search hit to the shared row shape."""
    case_name = str(_first(result, "caseName", "case_name"))
    citation = str(_first(result, "citation"))
    snippet = _snippet_text(_first(result, "snippet"))
    return {
        "state": state,
        "query": query,
        "source_url": _absolute_url(_first(result, "absolute_url", "url")),
        "title": case_name,
        "section": citation,
        "text": snippet,
        "court": str(_first(result, "court_id", "court")),
        "date_filed": str(_first(result, "dateFiled", "date_filed")),
        "docket_number": str(_first(result, "docketNumber", "docket_number")),
    }


def _request(
    url: str,
    params: Any,
    token: str,
    user_agent: str,
    timeout: float,
    throttle: HostThrottle,
) -> dict[str, Any]:
    throttle.wait(url)
    headers = {
        "Authorization": f"Token {token}",
        "User-Agent": user_agent,
        "Accept": "application/json",
    }
    try:
        response = requests.get(
            url,
            params=params,
            headers=headers,
            timeout=timeout,
        )
    except requests.RequestException as exc:
        raise CourtListenerError(f"request failed for {url}: {exc}") from exc
    if response.status_code in (401, 403):
        raise CourtListenerError(
            f"CourtListener rejected the token (HTTP {response.status_code})"
        )
    if response.status_code >= 400:
        raise CourtListenerError(f"HTTP {response.status_code} for {url}")
    try:
        data = response.json()
    except ValueError as exc:
        raise CourtListenerError(f"response for {url} was not JSON") from exc
    if not isinstance(data, dict):
        raise CourtListenerError(f"unexpected response for {url}")
    return data


def _search_params(query: str, courts: Iterable[str]) -> list[tuple[str, str]]:
    params = [("q", query), ("type", "o")]
    params.extend(("court", court) for court in courts)
    return params


def search_opinions(
    state: str,
    query: str,
    token: str,
    courts: Iterable[str] | None = None,
    limit: int | None = None,
    delay: float = 1.0,
    timeout: float = 30.0,
    user_agent: str | None = None,
) -> Iterator[dict[str, str]]:
    """Yield opinion rows, following pagination up to ``limit`` rows."""
    state = state.strip().upper()
    court_ids = list(courts or STATE_COURTS.get(state) or [])
    if not court_ids:
        raise CourtListenerError(
            f"no CourtListener court mapping for {state}; pass --court"
        )
    if limit is not None and limit < 0:
        raise ValueError("limit must not be negative")

    throttle = HostThrottle(delay)
    agent = user_agent or default_user_agent()
    params: Any = _search_params(query, court_ids)
    url: str | None = API_ROOT
    emitted = 0

    while url:
        data = _request(url, params, token, agent, timeout, throttle)
        results = data.get("results") or []
        if not isinstance(results, list):
            raise CourtListenerError("response has no usable 'results' list")
        for result in results:
            if not isinstance(result, dict):
                continue
            yield result_to_row(result, state, query)
            emitted += 1
            if limit is not None and emitted >= limit:
                return
        next_url = data.get("next")
        url = _absolute_url(next_url) if next_url else None
        params = None


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description="Search public CourtListener opinions into JSONL.",
    )
    parser.add_argument("--state", default="CO", help="two-letter state code")
    parser.add_argument("--query", required=True, help="search query")
    parser.add_argument("--out", required=True, help="JSONL output file")
    parser.add_argument(
        "--token-env",
        default="COURTLISTENER_TOKEN",
        help="environment variable holding the API token",
    )
    parser.add_argument(
        "--court",
        action="append",
        help="CourtListener court id (repeatable; default is per-state)",
    )
    parser.add_argument("--limit", type=int, help="cap the number of rows")
    parser.add_argument("--delay", type=float, default=1.0, help="seconds per request")
    parser.add_argument("--timeout", type=float, default=30.0, help="request timeout")
    return parser


def main(argv: Iterable[str] | None = None) -> int:
    parser = build_parser()
    args = parser.parse_args(list(argv) if argv is not None else None)

    token = os.environ.get(args.token_env)
    if not token:
        parser.error(f"environment variable {args.token_env} is not set")

    try:
        rows = list(
            search_opinions(
                state=args.state,
                query=args.query,
                token=token,
                courts=args.court,
                limit=args.limit,
                delay=args.delay,
                timeout=args.timeout,
            )
        )
    except (CourtListenerError, ValueError) as exc:
        print(f"error: {exc}", file=sys.stderr)
        return 1

    written = write_jsonl(rows, args.out)
    print(f"wrote {written} opinion(s) to {args.out}", file=sys.stderr)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
