"""Fetch public state legal pages into tidy JSONL rows.

The scraper is deliberately small and polite: one request per second per host,
robots.txt is obeyed, every response is cached on disk, and the User-Agent names
a contact address that a human must replace before a real run.

Run ``python -m entry.state_sources.scrape --help`` for the command line.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import re
import sys
import time
from collections.abc import Iterable
from dataclasses import dataclass
from pathlib import Path
from typing import Any
from urllib.parse import urlparse
from urllib.robotparser import RobotFileParser

import requests
import yaml
from bs4 import BeautifulSoup
from bs4.element import Tag

DEFAULT_CONTACT = "set-contact@example.com"
DEFAULT_DELAY_SECONDS = 1.0
DEFAULT_TIMEOUT_SECONDS = 30.0
DEFAULT_CACHE_DIR = ".cache/state_sources"

# A section is split only when the HTML actually marks sections. These selectors
# and id/class words are deliberately narrow: "section" must be a whole word.
_SECTION_WORD = re.compile(r"(?:^|[-_\s])sections?(?:$|[-_\s])", re.IGNORECASE)
_SECTION_TAGS = ("section", "article", "div", "li", "tr")
_HEADING_TAGS = ("h1", "h2", "h3", "h4", "h5", "h6")
_HEADING_MARKER = re.compile(
    r"^\s*(?:"
    r"§+\s*|"
    r"sec(?:tion)?\.?\s*|"
    r"art(?:icle)?\.?\s*|"
    r"\d{1,4}[A-Za-z]?(?:[.\-]\d+[A-Za-z]?)+\.?\s*|"
    r"\d+\.\s+"
    r")",
    re.IGNORECASE,
)
_BLOCK_BREAK = re.compile(r"\n\s*\n+")
_INLINE_SPACE = re.compile(r"[ \t\r\f\v]+")
_DROP_TAGS = ("script", "style", "noscript", "template")


class FetchError(RuntimeError):
    """A page could not be fetched or was not usable text."""


class RobotsDisallowed(FetchError):
    """robots.txt forbids fetching this URL."""


@dataclass(frozen=True)
class Source:
    """One seed URL from ``sources.yaml``."""

    state: str
    category: str
    name: str
    url: str
    verify: bool = True


@dataclass(frozen=True)
class SourceConfig:
    """Site-wide scraper settings from ``sources.yaml``."""

    contact: str
    user_agent: str
    delay_seconds: float
    cache_dir: str


@dataclass(frozen=True)
class CachedResponse:
    """A response body plus the little metadata the cache keeps."""

    status_code: int
    text: str
    content_type: str
    final_url: str
    from_cache: bool = False


def default_user_agent(contact: str = DEFAULT_CONTACT) -> str:
    """Build a User-Agent that always carries a contact address."""
    return f"halo-state-sources/0.1 (+mailto:{contact})"


def _normalise_state(value: str) -> str:
    state = str(value).strip().upper()
    if not re.fullmatch(r"[A-Z]{2}", state):
        raise ValueError(f"state must be a two-letter code, got {value!r}")
    return state


def load_sources(
    path: str | Path,
) -> tuple[SourceConfig, list[Source]]:
    """Load and validate a sources file.

    ``states`` maps a two-letter state code to a list of entries. Each entry has
    ``name``, ``category``, ``url`` and ``verify``. A flat ``sources`` list with
    a ``state`` key per entry is accepted too.
    """
    path = Path(path)
    try:
        data = yaml.safe_load(path.read_text(encoding="utf-8"))
    except OSError as exc:
        raise ValueError(f"cannot read sources file {path}: {exc}") from exc
    except yaml.YAMLError as exc:
        raise ValueError(f"cannot parse sources file {path}: {exc}") from exc

    if not isinstance(data, dict):
        raise ValueError("sources file must contain a mapping")

    contact = str(data.get("contact") or DEFAULT_CONTACT)
    user_agent = str(data.get("user_agent") or default_user_agent(contact))
    delay = float(data.get("delay_seconds", DEFAULT_DELAY_SECONDS))
    if delay < 0:
        raise ValueError("delay_seconds must not be negative")
    cache_dir = str(data.get("cache_dir") or DEFAULT_CACHE_DIR)
    config = SourceConfig(contact, user_agent, delay, cache_dir)

    sources: list[Source] = []
    states = data.get("states")
    if isinstance(states, dict):
        for state, entries in states.items():
            for entry in entries or []:
                sources.append(_source_from_entry(entry, state))
    elif isinstance(data.get("sources"), list):
        for entry in data["sources"]:
            sources.append(_source_from_entry(entry, None))
    else:
        raise ValueError("sources file needs a 'states' mapping or a 'sources' list")

    if not sources:
        raise ValueError("sources file contains no seed URLs")
    return config, sources


def _source_from_entry(entry: Any, state: str | None) -> Source:
    if not isinstance(entry, dict):
        raise ValueError(f"source entry must be a mapping, got {entry!r}")
    raw_state = entry.get("state", state)
    if raw_state is None:
        raise ValueError("each source needs a state")
    url = str(entry.get("url") or "").strip()
    if not url.startswith(("http://", "https://")):
        raise ValueError(f"source URL must be http(s), got {url!r}")
    name = str(entry.get("name") or url).strip()
    category = str(entry.get("category") or "uncategorised").strip()
    return Source(
        state=_normalise_state(str(raw_state)),
        category=category,
        name=name,
        url=url,
        verify=bool(entry.get("verify", False)),
    )


def select_sources(
    sources: Iterable[Source],
    states: Iterable[str] | None = None,
    limit: int | None = None,
) -> list[Source]:
    """Filter by state and cap the number of seed URLs."""
    wanted = {_normalise_state(state) for state in states or []}
    selected = [source for source in sources if not wanted or source.state in wanted]
    if limit is not None:
        if limit < 0:
            raise ValueError("limit must not be negative")
        selected = selected[:limit]
    return selected


class HostThrottle:
    """Keep at least ``delay`` seconds between requests to the same host."""

    def __init__(
        self,
        delay: float = DEFAULT_DELAY_SECONDS,
        clock: Any = time.monotonic,
        sleep: Any = time.sleep,
    ) -> None:
        self.delay = max(0.0, float(delay))
        self._clock = clock
        self._sleep = sleep
        self._last: dict[str, float] = {}

    def wait(self, url: str) -> None:
        host = urlparse(url).netloc.lower()
        now = self._clock()
        last = self._last.get(host)
        if last is not None:
            remaining = self.delay - (now - last)
            if remaining > 0:
                self._sleep(remaining)
                now = self._clock()
        self._last[host] = now


class DiskCache:
    """A tiny content cache keyed by the request URL."""

    def __init__(self, root: str | Path) -> None:
        self.root = Path(root)

    def _paths(self, url: str) -> tuple[Path, Path]:
        digest = hashlib.sha256(url.encode("utf-8")).hexdigest()
        base = self.root / digest[:2] / digest
        return base.with_suffix(".json"), base.with_suffix(".body")

    def get(self, url: str) -> CachedResponse | None:
        meta_path, body_path = self._paths(url)
        try:
            meta = json.loads(meta_path.read_text(encoding="utf-8"))
            text = body_path.read_text(encoding="utf-8")
        except (OSError, ValueError):
            return None
        if not isinstance(meta, dict) or meta.get("url") != url:
            return None
        return CachedResponse(
            status_code=int(meta.get("status_code", 0)),
            text=text,
            content_type=str(meta.get("content_type", "")),
            final_url=str(meta.get("final_url", url)),
            from_cache=True,
        )

    def put(self, url: str, response: CachedResponse) -> None:
        meta_path, body_path = self._paths(url)
        meta_path.parent.mkdir(parents=True, exist_ok=True)
        body_path.write_text(response.text, encoding="utf-8")
        meta = {
            "url": url,
            "status_code": response.status_code,
            "content_type": response.content_type,
            "final_url": response.final_url,
            "fetched_at": time.time(),
        }
        meta_path.write_text(
            json.dumps(meta, ensure_ascii=False, sort_keys=True),
            encoding="utf-8",
        )


class PoliteFetcher:
    """Fetch pages with a per-host delay, robots.txt checks and a disk cache."""

    def __init__(
        self,
        cache: DiskCache,
        user_agent: str = default_user_agent(),
        delay: float = DEFAULT_DELAY_SECONDS,
        timeout: float = DEFAULT_TIMEOUT_SECONDS,
        session: Any | None = None,
        throttle: HostThrottle | None = None,
    ) -> None:
        self.cache = cache
        self.user_agent = user_agent
        self.timeout = float(timeout)
        self.session = session or requests.Session()
        self.session.headers.update({"User-Agent": self.user_agent})
        self.throttle = throttle or HostThrottle(delay)
        self._robots: dict[str, RobotFileParser] = {}

    def _get(self, url: str) -> CachedResponse:
        cached = self.cache.get(url)
        if cached is not None:
            return cached
        self.throttle.wait(url)
        try:
            response = self.session.get(
                url,
                timeout=self.timeout,
                allow_redirects=True,
            )
        except requests.RequestException as exc:
            raise FetchError(f"request failed for {url}: {exc}") from exc
        entry = CachedResponse(
            status_code=int(response.status_code),
            text=response.text or "",
            content_type=response.headers.get("content-type", ""),
            final_url=str(getattr(response, "url", url)),
        )
        self.cache.put(url, entry)
        return entry

    def robots_for(self, url: str) -> RobotFileParser:
        parsed = urlparse(url)
        origin = f"{parsed.scheme}://{parsed.netloc}"
        cached = self._robots.get(origin)
        if cached is not None:
            return cached

        parser = RobotFileParser()
        robots_url = f"{origin}/robots.txt"
        parser.set_url(robots_url)
        try:
            response = self._get(robots_url)
        except FetchError:
            parser.disallow_all = True
        else:
            if response.status_code in (401, 403) or response.status_code >= 500:
                parser.disallow_all = True
            elif response.status_code >= 400:
                parser.allow_all = True
            else:
                parser.parse(response.text.splitlines())
        self._robots[origin] = parser
        return parser

    def allowed(self, url: str) -> bool:
        return self.robots_for(url).can_fetch(self.user_agent, url)

    def fetch(self, url: str) -> CachedResponse:
        if not self.allowed(url):
            raise RobotsDisallowed(f"robots.txt disallows {url}")
        response = self._get(url)
        if response.status_code >= 400:
            raise FetchError(
                f"HTTP {response.status_code} for {url}",
            )
        return response


def _clean_line(value: str) -> str:
    return _INLINE_SPACE.sub(" ", value).strip()


def _normalise_text(value: str) -> str:
    lines = [_clean_line(line) for line in value.splitlines()]
    text = "\n".join(line for line in lines if line)
    return _BLOCK_BREAK.sub("\n\n", text).strip()


def _clean_node_text(node: Tag) -> str:
    return _normalise_text(node.get_text(separator="\n", strip=True))


def _strip_noise(soup: BeautifulSoup) -> None:
    for tag in soup.find_all(_DROP_TAGS):
        tag.decompose()
    for tag in soup.find_all(["nav", "footer"]):
        tag.decompose()
    for tag in soup.select('[role="navigation"], [role="banner"], [role="contentinfo"]'):
        tag.decompose()


def _page_title(soup: BeautifulSoup, fallback: str) -> str:
    if soup.title is not None:
        title = _clean_line(soup.title.get_text(" ", strip=True))
        if title:
            return title
    heading = soup.find("h1")
    if heading is not None:
        title = _clean_line(heading.get_text(" ", strip=True))
        if title:
            return title
    return fallback


def _has_section_marker(tag: Tag) -> bool:
    if tag.get("data-section"):
        return True
    ident = " ".join(
        [
            str(tag.get("id") or ""),
            " ".join(str(value) for value in tag.get("class") or []),
        ]
    )
    if _SECTION_WORD.search(ident):
        return True
    return tag.name in ("section", "article") and tag.find(_HEADING_TAGS) is not None


def _section_containers(soup: BeautifulSoup) -> list[Tag]:
    candidates = [
        tag
        for tag in soup.find_all(_SECTION_TAGS)
        if _has_section_marker(tag)
    ]
    candidate_set = set(candidates)
    selected: list[Tag] = []
    for tag in candidates:
        if any(parent in candidate_set for parent in tag.parents):
            continue
        if len(_clean_node_text(tag)) < 20:
            continue
        selected.append(tag)
    return selected


def _section_label(tag: Tag, index: int) -> str:
    value = tag.get("data-section")
    if isinstance(value, list):
        value = " ".join(str(part) for part in value)
    if value:
        label = _clean_line(str(value))
        if label:
            return label
    heading = tag.find(_HEADING_TAGS)
    if heading is not None:
        label = _clean_line(heading.get_text(" ", strip=True))
        if label:
            return label
    ident = tag.get("id")
    if ident:
        return _clean_line(str(ident))
    return f"Section {index}"


def _heading_markers(soup: BeautifulSoup) -> list[Tag]:
    markers: list[Tag] = []
    for heading in soup.find_all(_HEADING_TAGS):
        text = _clean_line(heading.get_text(" ", strip=True))
        if text and _HEADING_MARKER.match(text):
            markers.append(heading)
    return markers


def _split_by_headings(soup: BeautifulSoup) -> list[dict[str, str]] | None:
    markers = _heading_markers(soup)
    if len(markers) < 2:
        return None

    marker_set = set(markers)
    rows: list[dict[str, str]] = []
    for index, heading in enumerate(markers, start=1):
        label = _clean_line(heading.get_text(" ", strip=True))
        pieces: list[str] = []
        for node in heading.next_elements:
            if isinstance(node, Tag) and node in marker_set:
                break
            if isinstance(node, str):
                pieces.append(str(node))
        text = _normalise_text(" ".join(pieces))
        if text:
            rows.append({"section": label or f"Section {index}", "text": text})
    return rows or None


def page_to_rows(
    state: str,
    source_url: str,
    html: str,
    fallback_title: str = "",
) -> list[dict[str, str]]:
    """Turn one HTML page into rows, splitting statute sections when marked."""
    soup = BeautifulSoup(html or "", "html.parser")
    _strip_noise(soup)
    title = _page_title(soup, fallback_title)
    rows: list[dict[str, str]] = []

    containers = _section_containers(soup)
    if containers:
        for index, container in enumerate(containers, start=1):
            text = _clean_node_text(container)
            if text:
                rows.append(
                    {"section": _section_label(container, index), "text": text}
                )
    else:
        heading_rows = _split_by_headings(soup)
        if heading_rows:
            rows.extend(heading_rows)

    if not rows:
        body = soup.body or soup
        text = _clean_node_text(body)
        if text:
            rows.append({"section": "", "text": text})

    return [
        {
            "state": _normalise_state(state),
            "source_url": source_url,
            "title": title,
            "section": row["section"],
            "text": row["text"],
        }
        for row in rows
    ]


def scrape_source(source: Source, fetcher: PoliteFetcher) -> list[dict[str, str]]:
    """Fetch one source and return its rows."""
    response = fetcher.fetch(source.url)
    content_type = response.content_type.lower()
    if content_type and "html" not in content_type and "xml" not in content_type:
        raise FetchError(f"expected HTML for {source.url}, got {content_type}")
    return page_to_rows(source.state, source.url, response.text, source.name)


def dedupe_rows(rows: Iterable[dict[str, str]]) -> list[dict[str, str]]:
    """Drop exact duplicates while keeping the first occurrence."""
    seen: set[tuple[str, str, str, str]] = set()
    unique: list[dict[str, str]] = []
    for row in rows:
        key = (
            row.get("state", ""),
            row.get("source_url", ""),
            row.get("section", ""),
            row.get("text", ""),
        )
        if key in seen:
            continue
        seen.add(key)
        unique.append(row)
    return unique


def write_jsonl(rows: Iterable[dict[str, Any]], path: str | Path) -> int:
    """Write rows as UTF-8 JSONL and return how many were written."""
    target = Path(path)
    target.parent.mkdir(parents=True, exist_ok=True)
    count = 0
    with target.open("w", encoding="utf-8") as handle:
        for row in rows:
            handle.write(json.dumps(row, ensure_ascii=False) + "\n")
            count += 1
    return count


def _parse_states(values: Iterable[str] | None) -> list[str]:
    states: list[str] = []
    for value in values or []:
        states.extend(part for part in value.replace(",", " ").split() if part)
    return states


def _print_plan(sources: Iterable[Source], config: SourceConfig) -> None:
    sources = list(sources)
    print(f"plan: {len(sources)} source(s)")
    print(f"contact: {config.contact}")
    print(f"cache: {config.cache_dir}")
    for index, source in enumerate(sources, start=1):
        flag = "verify" if source.verify else "unverified"
        print(
            f"{index}\t{source.state}\t{source.category}\t{source.url}"
            f"\t{flag}\t{source.name}"
        )


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description="Fetch public state legal pages into JSONL rows.",
    )
    parser.add_argument("--sources", required=True, help="sources.yaml file")
    parser.add_argument("--out", required=True, help="JSONL output file")
    parser.add_argument(
        "--state",
        action="append",
        help="only these states (repeatable or comma-separated)",
    )
    parser.add_argument("--limit", type=int, help="cap the number of seed URLs")
    parser.add_argument(
        "--dry-run",
        action="store_true",
        help="print the plan without touching the network",
    )
    parser.add_argument("--cache-dir", help="override the on-disk cache directory")
    parser.add_argument("--delay", type=float, help="seconds between requests per host")
    parser.add_argument("--timeout", type=float, help="request timeout in seconds")
    parser.add_argument("--contact", help="contact address used in the User-Agent")
    parser.add_argument("--user-agent", help="override the whole User-Agent")
    return parser


def main(argv: Iterable[str] | None = None) -> int:
    args = build_parser().parse_args(list(argv) if argv is not None else None)

    try:
        config, sources = load_sources(args.sources)
        selected = select_sources(
            sources,
            states=_parse_states(args.state),
            limit=args.limit,
        )
    except ValueError as exc:
        print(f"error: {exc}", file=sys.stderr)
        return 2

    contact = args.contact or config.contact
    user_agent = (
        args.user_agent
        or (default_user_agent(contact) if args.contact else config.user_agent)
    )
    cache_dir = args.cache_dir or config.cache_dir
    delay = config.delay_seconds if args.delay is None else args.delay
    timeout = DEFAULT_TIMEOUT_SECONDS if args.timeout is None else args.timeout
    run_config = SourceConfig(contact, user_agent, delay, cache_dir)

    if args.dry_run:
        _print_plan(selected, run_config)
        return 0

    fetcher = PoliteFetcher(
        DiskCache(cache_dir),
        user_agent=user_agent,
        delay=delay,
        timeout=timeout,
    )

    rows: list[dict[str, str]] = []
    failures = 0
    for source in selected:
        try:
            source_rows = scrape_source(source, fetcher)
        except RobotsDisallowed as exc:
            failures += 1
            print(f"skip: {exc}", file=sys.stderr)
            continue
        except FetchError as exc:
            failures += 1
            print(f"warn: {exc}", file=sys.stderr)
            continue
        rows.extend(source_rows)
        print(
            f"fetched {source.state} {source.url} ({len(source_rows)} row(s))",
            file=sys.stderr,
        )

    unique = dedupe_rows(rows)
    written = write_jsonl(unique, args.out)
    print(
        f"wrote {written} row(s) to {args.out} from {len(selected)} source(s)"
        f"; {failures} failure(s)",
        file=sys.stderr,
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
