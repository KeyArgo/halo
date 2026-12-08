import json
from pathlib import Path

import pytest

from entry.state_sources import courtlistener

FIXTURES = Path(__file__).parent / "fixtures"


def fixture(name):
    return (FIXTURES / name).read_text(encoding="utf-8")


class FakeResponse:
    def __init__(self, status_code=200, payload=None, text=""):
        self.status_code = status_code
        self._payload = payload
        self.text = text

    def json(self):
        if self._payload is None:
            raise ValueError("no json")
        return self._payload


def test_main_reads_token_from_env_and_writes_rows(tmp_path, monkeypatch):
    payload = json.loads(fixture("courtlistener_search.json"))
    calls = []

    def fake_get(url, params=None, headers=None, timeout=None):
        calls.append({"url": url, "params": params, "headers": headers})
        return FakeResponse(200, payload)

    monkeypatch.setattr(courtlistener.requests, "get", fake_get)
    monkeypatch.setenv("TEST_COURTLISTENER_TOKEN", "secret-token")
    out = tmp_path / "opinions.jsonl"

    code = courtlistener.main(
        [
            "--state",
            "CO",
            "--query",
            "security deposit",
            "--token-env",
            "TEST_COURTLISTENER_TOKEN",
            "--out",
            str(out),
            "--delay",
            "0",
        ]
    )

    assert code == 0
    rows = [
        json.loads(line)
        for line in out.read_text(encoding="utf-8").splitlines()
    ]
    assert len(rows) == 2
    assert rows[0]["state"] == "CO"
    assert rows[0]["title"] == "Smith v. Jones"
    assert rows[0]["section"] == "123 P.3d 456"
    assert rows[0]["text"] == "The tenant must vacate the premises within five days."
    assert rows[0]["source_url"] == "https://www.courtlistener.com/opinion/1/smith-v-jones/"
    assert rows[0]["court"] == "colo"
    assert rows[0]["docket_number"] == "20CV1"
    assert rows[1]["source_url"].startswith("https://www.courtlistener.com/opinion/2/")

    params = calls[0]["params"]
    assert ("q", "security deposit") in params
    assert ("type", "o") in params
    assert ("court", "colo") in params
    assert ("court", "coloctapp") in params
    assert calls[0]["headers"]["Authorization"] == "Token secret-token"
    assert "secret-token" not in out.read_text(encoding="utf-8")


def test_missing_token_is_refused(tmp_path, monkeypatch):
    monkeypatch.delenv("MISSING_COURTLISTENER_TOKEN", raising=False)

    with pytest.raises(SystemExit):
        courtlistener.main(
            [
                "--state",
                "CO",
                "--query",
                "eviction",
                "--token-env",
                "MISSING_COURTLISTENER_TOKEN",
                "--out",
                str(tmp_path / "opinions.jsonl"),
            ]
        )


def test_limit_stops_before_the_next_page(monkeypatch):
    page_one = {
        "count": 3,
        "next": "https://www.courtlistener.com/api/rest/v4/search/?page=2",
        "results": [
            {"caseName": "One", "absolute_url": "/opinion/1/one/"},
            {"caseName": "Two", "absolute_url": "/opinion/2/two/"},
        ],
    }
    page_two = {
        "count": 3,
        "next": None,
        "results": [{"caseName": "Three", "absolute_url": "/opinion/3/three/"}],
    }
    calls = []

    def fake_get(url, params=None, headers=None, timeout=None):
        calls.append(url)
        return FakeResponse(200, page_one if len(calls) == 1 else page_two)

    monkeypatch.setattr(courtlistener.requests, "get", fake_get)

    rows = list(
        courtlistener.search_opinions(
            "CO", "eviction", "token", limit=1, delay=0
        )
    )
    assert len(rows) == 1
    assert len(calls) == 1

    calls.clear()
    rows = list(
        courtlistener.search_opinions(
            "CO", "eviction", "token", limit=3, delay=0
        )
    )
    assert len(rows) == 3
    assert rows[2]["title"] == "Three"
    assert len(calls) == 2


def test_unknown_state_needs_an_explicit_court():
    with pytest.raises(courtlistener.CourtListenerError, match="--court"):
        list(courtlistener.search_opinions("ZZ", "query", "token", delay=0))
