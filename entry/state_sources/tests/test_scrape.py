import json
from pathlib import Path

import pytest

from entry.state_sources import scrape

FIXTURES = Path(__file__).parent / "fixtures"
PROJECT = Path(__file__).resolve().parents[1]


def fixture(name):
    return (FIXTURES / name).read_text(encoding="utf-8")


class FakeResponse:
    def __init__(self, status_code=200, text="", headers=None, url=""):
        self.status_code = status_code
        self.text = text
        self.headers = headers or {}
        self.url = url


class FakeSession:
    def __init__(self, responses):
        self.responses = responses
        self.headers = {}
        self.calls = []

    def get(self, url, timeout=None, allow_redirects=True):
        self.calls.append(url)
        if url in self.responses:
            return self.responses[url]
        return FakeResponse(404, "", {"content-type": "text/plain"}, url)


class ExplodingSession:
    def __init__(self):
        self.headers = {}

    def get(self, *args, **kwargs):
        raise AssertionError("network must not be used")


def test_default_user_agent_carries_contact_placeholder():
    agent = scrape.default_user_agent(scrape.DEFAULT_CONTACT)

    assert "mailto:" in agent
    assert scrape.DEFAULT_CONTACT in agent


def test_sources_file_lists_every_state_and_is_marked_for_review():
    config, sources = scrape.load_sources(PROJECT / "sources.yaml")

    assert config.contact
    assert {source.state for source in sources} == {"CO", "CA", "TX", "LA"}
    assert len(sources) == 20
    assert all(source.verify for source in sources)
    assert all(source.url.startswith("https://") for source in sources)


def test_load_sources_rejects_non_http_url(tmp_path):
    path = tmp_path / "sources.yaml"
    path.write_text(
        "states:\n"
        "  CO:\n"
        "    - name: bad\n"
        "      category: test\n"
        "      url: ftp://example.test/page\n"
        "      verify: true\n",
        encoding="utf-8",
    )

    with pytest.raises(ValueError, match="http"):
        scrape.load_sources(path)


def test_select_sources_filters_state_and_limit():
    _, sources = scrape.load_sources(PROJECT / "sources.yaml")

    colorado = scrape.select_sources(sources, states=["co"])
    assert colorado
    assert all(source.state == "CO" for source in colorado)

    limited = scrape.select_sources(sources, states=["CO", "CA"], limit=3)
    assert len(limited) == 3
    assert [source.state for source in limited] == ["CO", "CO", "CO"]


def test_statute_page_splits_marked_sections():
    rows = scrape.page_to_rows(
        "CO",
        "https://example.test/statutes",
        fixture("statute_sections.html"),
        "Fallback title",
    )

    assert [row["section"] for row in rows] == ["38-12-101", "38-12-102"]
    assert all(row["state"] == "CO" for row in rows)
    assert all(row["source_url"] == "https://example.test/statutes" for row in rows)
    assert all(row["title"] == "Colorado Revised Statutes 38-12" for row in rows)
    assert "Short title" in rows[0]["text"]
    assert "tenant" in rows[1]["text"]
    for row in rows:
        assert "SHOULD_NOT_APPEAR" not in row["text"]


def test_page_without_section_markers_is_one_row():
    rows = scrape.page_to_rows(
        "CO",
        "https://example.test/eviction",
        fixture("simple_page.html"),
        "Fallback title",
    )

    assert len(rows) == 1
    assert rows[0]["section"] == ""
    assert rows[0]["title"] == "Eviction | Example Courts"
    assert "Keep every notice" in rows[0]["text"]
    assert "SHOULD_NOT_APPEAR" not in rows[0]["text"]


def test_heading_markers_split_a_page_into_sections():
    rows = scrape.page_to_rows(
        "TX",
        "https://example.test/rules",
        fixture("heading_sections.html"),
        "Fallback title",
    )

    assert [row["section"] for row in rows] == ["1. Definitions", "2. Notice"]
    assert "trial court" in rows[0]["text"]
    assert "written notice" in rows[1]["text"]


def test_host_throttle_waits_once_per_host():
    now = [100.0]
    slept = []

    def clock():
        return now[0]

    def sleep(seconds):
        slept.append(seconds)
        now[0] += seconds

    throttle = scrape.HostThrottle(1.0, clock=clock, sleep=sleep)
    throttle.wait("https://a.test/one")
    throttle.wait("https://a.test/two")
    assert slept == [pytest.approx(1.0)]

    slept.clear()
    throttle.wait("https://b.test/one")
    assert slept == []


def test_robots_disallow_blocks_the_page_request(tmp_path):
    page_url = "https://example.test/private/page"
    robots_url = "https://example.test/robots.txt"
    session = FakeSession(
        {
            robots_url: FakeResponse(
                200,
                "User-agent: *\nDisallow: /private\n",
                {"content-type": "text/plain"},
                robots_url,
            )
        }
    )
    fetcher = scrape.PoliteFetcher(
        scrape.DiskCache(tmp_path),
        user_agent="test-agent",
        delay=0,
        session=session,
    )

    with pytest.raises(scrape.RobotsDisallowed):
        fetcher.fetch(page_url)

    assert page_url not in session.calls


def test_disk_cache_avoids_a_second_network_call(tmp_path):
    page_url = "https://example.test/page"
    robots_url = "https://example.test/robots.txt"
    html = fixture("simple_page.html")
    session = FakeSession(
        {
            robots_url: FakeResponse(404, "", {"content-type": "text/plain"}, robots_url),
            page_url: FakeResponse(200, html, {"content-type": "text/html"}, page_url),
        }
    )
    first = scrape.PoliteFetcher(
        scrape.DiskCache(tmp_path),
        user_agent="test-agent",
        delay=0,
        session=session,
    )
    assert first.fetch(page_url).text == html
    assert session.calls == [robots_url, page_url]

    second = scrape.PoliteFetcher(
        scrape.DiskCache(tmp_path),
        user_agent="test-agent",
        delay=0,
        session=ExplodingSession(),
    )
    cached = second.fetch(page_url)

    assert cached.from_cache is True
    assert cached.text == html


def test_dry_run_prints_plan_without_network(tmp_path, capsys, monkeypatch):
    sources = tmp_path / "sources.yaml"
    sources.write_text(
        "states:\n"
        "  CO:\n"
        "    - name: Colorado page\n"
        "      category: test\n"
        "      url: https://example.test/co\n"
        "      verify: true\n"
        "  CA:\n"
        "    - name: California page\n"
        "      category: test\n"
        "      url: https://example.test/ca\n"
        "      verify: true\n",
        encoding="utf-8",
    )

    def no_session():
        raise AssertionError("dry-run must not create a session")

    monkeypatch.setattr(scrape.requests, "Session", no_session)
    out = tmp_path / "rows.jsonl"
    code = scrape.main(
        ["--sources", str(sources), "--out", str(out), "--dry-run"]
    )

    printed = capsys.readouterr().out
    assert code == 0
    assert "https://example.test/co" in printed
    assert "https://example.test/ca" in printed
    assert not out.exists()


def test_dry_run_honours_state_and_limit(tmp_path, capsys):
    sources = PROJECT / "sources.yaml"
    out = tmp_path / "rows.jsonl"

    code = scrape.main(
        [
            "--sources",
            str(sources),
            "--out",
            str(out),
            "--state",
            "CA",
            "--limit",
            "2",
            "--dry-run",
        ]
    )
    printed = capsys.readouterr().out

    assert code == 0
    assert "plan: 2 source(s)" in printed
    assert "CA" in printed
    assert "https://selfhelp.courts.ca.gov/eviction" not in printed


def test_cli_writes_rows_with_a_fake_session(tmp_path, monkeypatch):
    page_url = "https://example.test/statutes"
    robots_url = "https://example.test/robots.txt"
    sources = tmp_path / "sources.yaml"
    sources.write_text(
        "states:\n"
        "  CO:\n"
        "    - name: Example statutes\n"
        "      category: test\n"
        "      url: https://example.test/statutes\n"
        "      verify: true\n",
        encoding="utf-8",
    )
    session = FakeSession(
        {
            robots_url: FakeResponse(404, "", {"content-type": "text/plain"}, robots_url),
            page_url: FakeResponse(
                200,
                fixture("statute_sections.html"),
                {"content-type": "text/html"},
                page_url,
            ),
        }
    )
    monkeypatch.setattr(scrape.requests, "Session", lambda: session)
    out = tmp_path / "rows.jsonl"

    code = scrape.main(
        [
            "--sources",
            str(sources),
            "--out",
            str(out),
            "--cache-dir",
            str(tmp_path / "cache"),
        ]
    )

    assert code == 0
    rows = [
        json.loads(line)
        for line in out.read_text(encoding="utf-8").splitlines()
    ]
    assert len(rows) == 2
    assert [row["section"] for row in rows] == ["38-12-101", "38-12-102"]


def test_bare_section_tags_with_headings_are_split():
    html = (
        "<html><head><title>Example Code</title></head><body>"
        "<section><h2>§ 1. First</h2><p>The first section has enough text.</p></section>"
        "<section><h2>§ 2. Second</h2><p>The second section has enough text.</p></section>"
        "</body></html>"
    )

    rows = scrape.page_to_rows("LA", "https://example.test/code", html, "Fallback")

    assert [row["section"] for row in rows] == ["§ 1. First", "§ 2. Second"]
