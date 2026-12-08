from entry.colorado_data import passages as passages_module
from entry.colorado_data.passages import chunk_opinion, fetch_case


def test_chunker_respects_limits_and_is_deterministic():
    sentence = (
        "The tenant may ask the court for more time to move out of the home."
    )
    text = " ".join([sentence] * 12)
    chunks = chunk_opinion(text, target_words=50, max_words=80)

    assert chunks
    assert all(40 <= len(chunk.split()) <= 80 for chunk in chunks)
    assert chunks == chunk_opinion(text, target_words=50, max_words=80)


def test_chunker_drops_short_chunks():
    assert chunk_opinion("A very short sentence.") == []


def test_chunker_drops_citation_heavy_chunks():
    line = (
        "The court reviewed 123 P.2d 456 and 789 P.3d 101 and Colo. 55 and "
        "§ 12-34-567 and 42 P.2d 7 and 88 P.3d 9 and Colo. 3 and § 1-2-3 "
        "and 5 P.2d 6 and 7 P.3d 8. "
    )
    assert chunk_opinion(line * 3) == []


def test_fetch_case_caches_successful_result(tmp_path, monkeypatch):
    calls = []

    class FakeResponse:
        def raise_for_status(self):
            return None

        def json(self):
            return {
                "citation": "1 P.3d 2",
                "title": "Example",
                "source_type": "caselaw",
                "jurisdiction": "CO",
                "full_text": "A short opinion.",
            }

    def fake_get(url, params=None, timeout=None):
        calls.append(url)
        return FakeResponse()

    monkeypatch.setattr(passages_module.requests, "get", fake_get)

    first = fetch_case("1 P.3d 2", cache_dir=tmp_path)
    second = fetch_case("1 P.3d 2", cache_dir=tmp_path)

    assert first == second
    assert first["full_text"] == "A short opinion."
    assert len(calls) == 1


def test_fetch_case_rejects_non_colorado_caselaw(tmp_path, monkeypatch):
    class FakeResponse:
        def raise_for_status(self):
            return None

        def json(self):
            return {
                "citation": "1 P.3d 3",
                "source_type": "caselaw",
                "jurisdiction": "WY",
                "full_text": "An out of state opinion.",
            }

    monkeypatch.setattr(
        passages_module.requests,
        "get",
        lambda url, params=None, timeout=None: FakeResponse(),
    )

    assert fetch_case("1 P.3d 3", cache_dir=tmp_path) is None
    assert list(tmp_path.iterdir()) == []


def test_opinion_sections_splits_at_dissent():
    from entry.colorado_data.passages import opinion_sections

    text = "The court holds the statute applies.\n\n---\n\nJustice KOURLIS,\n\ndissenting:\n\nI respectfully dissent."
    sections = opinion_sections(text)
    assert [name for name, _ in sections] == ["majority", "separate"]
    assert "dissent" not in sections[0][1]
    assert opinion_sections("No separate opinion here.") == [("majority", "No separate opinion here.")]
