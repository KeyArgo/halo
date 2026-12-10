import hashlib
import json

from entry.state_sources import cap_passages as cap

MAJORITY = (
    "The landlord must return the security deposit to the tenant within one month "
    "after the tenant vacates the premises and provides a forwarding address in writing. "
    "If the landlord withholds any portion of the deposit, the landlord must provide "
    "the tenant with a written statement listing each reason for the withholding and "
    "the exact amount withheld from the deposit."
)
DISSENT = (
    "I respectfully dissent because the majority ignores the plain language of the "
    "statute and the settled expectations of the parties who signed the lease. The "
    "record shows that the tenant never gave a forwarding address and that the landlord "
    "acted reasonably under the circumstances presented by this difficult case."
)

BASE = "https://static.case.law/ad3d"


def _case(file_name, jurisdiction, cite, title):
    return {
        "id": 1,
        "name_abbreviation": title,
        "decision_date": "2010-01-01",
        "citations": [{"type": "official", "cite": cite}],
        "court": {"name": "Supreme Court, New York County"},
        "jurisdiction": {"name_long": jurisdiction},
        "file_name": file_name,
    }


def _bucket():
    return {
        f"{BASE}/VolumesMetadata.json": [
            {"volume_folder": "10", "publication_year": 2010},
            {"volume_folder": "9", "publication_year": 2000},
        ],
        f"{BASE}/10/CasesMetadata.json": [
            _case("0001-01", "New York", "99 A.D.3d 1", "Smith v. Jones"),
            _case("0001-02", "Colorado", "99 A.D.3d 2", "Other v. State"),
            _case("0001-03", "New York", "99 A.D.3d 3", "Later v. Case"),
        ],
        f"{BASE}/9/CasesMetadata.json": [
            _case("0001-01", "New York", "1 A.D.2d 1", "Old v. Case"),
        ],
        f"{BASE}/10/cases/0001-01.json": {
            "casebody": {
                "opinions": [
                    {"type": "majority", "text": MAJORITY},
                    {"type": "dissent", "text": DISSENT},
                ]
            }
        },
        f"{BASE}/10/cases/0001-02.json": {
            "casebody": {"opinions": [{"type": "majority", "text": MAJORITY}]}
        },
        f"{BASE}/10/cases/0001-03.json": {
            "casebody": {"opinions": [{"type": "majority", "text": MAJORITY}]}
        },
        f"{BASE}/9/cases/0001-01.json": {
            "casebody": {"opinions": [{"type": "majority", "text": MAJORITY}]}
        },
    }


def _run(tmp_path, monkeypatch, bucket, calls, seeds, per_seed=1, max_cases=40):
    def fake_get(url):
        calls.append(url)
        return bucket[url]

    monkeypatch.setattr(cap, "_get_json", fake_get)
    seeds_path = tmp_path / "seeds.txt"
    seeds_path.write_text(seeds, encoding="utf-8")
    out = tmp_path / "out"
    code = cap.main(
        [
            "--state",
            "New York",
            "--reporters",
            "ad3d",
            "--seeds",
            str(seeds_path),
            "--per-seed",
            str(per_seed),
            "--max-cases",
            str(max_cases),
            "--min-year",
            "2005",
            "--out",
            str(out),
            "--delay",
            "0",
        ]
    )
    rows = [
        json.loads(line)
        for line in (out / "passages.jsonl").read_text(encoding="utf-8").splitlines()
    ]
    split = json.loads((out / "split.json").read_text(encoding="utf-8"))
    return code, rows, split


def test_jurisdiction_seeds_sections_and_ids(tmp_path, monkeypatch):
    calls = []
    code, rows, split = _run(
        tmp_path, monkeypatch, _bucket(), calls, "# note\n\nsecurity deposit\n"
    )

    assert code == 0
    assert {row["case_id"] for row in rows} == {"99 A.D.3d 1"}
    assert {row["section"] for row in rows} == {"majority", "separate"}
    assert all(row["jurisdiction"] == "New York" for row in rows)
    assert all(row["seed"] == "security deposit" for row in rows)
    assert all(row["court"] == "Supreme Court, New York County" for row in rows)

    for index, row in enumerate(rows):
        expected = hashlib.sha1(
            f"{row['case_id']}:{index}".encode("utf-8")
        ).hexdigest()[:12]
        assert row["passage_id"] == expected
        assert row["source_url"] == f"{BASE}/10/cases/0001-01.json"

    assert {row["case_id"] for row in rows} == set(split) == {"99 A.D.3d 1"}
    assert not any("/9/" in url for url in calls)


def test_per_seed_cap_stops_after_limit(tmp_path, monkeypatch):
    calls = []
    _, rows, _ = _run(
        tmp_path, monkeypatch, _bucket(), calls, "security deposit\n", per_seed=1
    )

    assert {row["case_id"] for row in rows} == {"99 A.D.3d 1"}
    assert not any("0001-03" in url for url in calls)


def test_no_seed_match_writes_nothing(tmp_path, monkeypatch):
    calls = []
    code, rows, split = _run(
        tmp_path, monkeypatch, _bucket(), calls, "unheard of phrase\n"
    )

    assert code == 0
    assert rows == []
    assert split == {}


def test_same_case_citation_is_never_kept_twice(tmp_path, monkeypatch):
    bucket = _bucket()
    bucket[f"{BASE}/10/CasesMetadata.json"].append(
        _case("0001-04", "New York", "99 A.D.3d 1", "Duplicate v. Cite")
    )
    bucket[f"{BASE}/10/cases/0001-04.json"] = {
        "casebody": {"opinions": [{"type": "majority", "text": MAJORITY}]}
    }

    calls = []
    _, _, split = _run(
        tmp_path, monkeypatch, bucket, calls, "security deposit\n", per_seed=5
    )

    assert set(split) == {"99 A.D.3d 1", "99 A.D.3d 3"}
    assert not any("0001-04" in url for url in calls)


def test_cache_reuse_makes_no_network_calls(tmp_path, monkeypatch):
    calls = []
    _run(tmp_path, monkeypatch, _bucket(), calls, "security deposit\n")
    assert calls

    calls.clear()
    _run(tmp_path, monkeypatch, _bucket(), calls, "security deposit\n")
    assert calls == []
