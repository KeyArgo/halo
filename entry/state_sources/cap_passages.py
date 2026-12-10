"""Fetch state court opinions from the Caselaw Access Project static bucket."""

from __future__ import annotations

import argparse
import hashlib
import json
import sys
import time
from pathlib import Path
from typing import Any

import requests

from entry.colorado_data.passages import chunk_opinion

BUCKET = "https://static.case.law"


def _get_json(url: str) -> Any:
    response = requests.get(url, timeout=30)
    response.raise_for_status()
    return response.json()


class _Pacer:
    """Sleep between real network requests, never between cache reads."""

    def __init__(self, delay: float) -> None:
        self.delay, self._last = max(delay, 0.0), None

    def wait(self) -> None:
        if self._last is not None and self.delay:
            time.sleep(max(0.0, self.delay - (time.monotonic() - self._last)))

    def mark(self) -> None:
        self._last = time.monotonic()


def _cached_json(url: str, path: Path, pacer: _Pacer) -> Any:
    if path.is_file():
        try:
            return json.loads(path.read_text(encoding="utf-8"))
        except (OSError, ValueError):
            pass
    pacer.wait()
    try:
        data = _get_json(url)
    except (requests.RequestException, ValueError) as exc:
        print(f"warning: request failed for {url}: {exc}", file=sys.stderr)
        return None
    finally:
        pacer.mark()
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(data, ensure_ascii=False), encoding="utf-8")
    return data


def _read_seeds(path: str | Path) -> list[str]:
    lines = (line.strip() for line in Path(path).read_text(encoding="utf-8").splitlines())
    return [line.lower() for line in lines if line and not line.startswith("#")]


def _as_int(value: Any) -> int:
    try:
        return int(str(value))
    except (TypeError, ValueError):
        return -1

def _volume_key(volume: dict[str, Any]) -> tuple[int, int]:
    return _as_int(volume.get("publication_year")), _as_int(volume.get("volume_folder"))

def _citation(case: dict[str, Any]) -> str:
    citations = case.get("citations") or []
    for wanted in ("official", None):
        for c in citations:
            if isinstance(c, dict) and c.get("cite") and wanted in (None, c.get("type")):
                return c["cite"]
    return ""

def _collect(args: argparse.Namespace) -> tuple[list[dict[str, Any]], int, dict[str, int]]:
    seeds = _read_seeds(args.seeds)
    counts = dict.fromkeys(seeds, 0)
    pacer = _Pacer(args.delay)
    cache_root = Path(args.cache_dir) if args.cache_dir else Path(args.out) / "cache"
    reporters = [name.strip() for name in args.reporters.split(",") if name.strip()]
    rows: list[dict[str, Any]] = []
    seen: set[str] = set()

    def done() -> bool:
        return len(seen) >= args.max_cases or all(counts[s] >= args.per_seed for s in seeds)

    for reporter in reporters:
        if done():
            break
        volumes = _cached_json(
            f"{BUCKET}/{reporter}/VolumesMetadata.json",
            cache_root / reporter / "VolumesMetadata.json", pacer,
        )
        if not isinstance(volumes, list):
            continue
        wanted = [v for v in volumes if _volume_key(v)[0] >= args.min_year]
        wanted.sort(key=_volume_key, reverse=True)
        for volume in wanted:
            if done():
                break
            folder = str(volume.get("volume_folder"))
            cases = _cached_json(
                f"{BUCKET}/{reporter}/{folder}/CasesMetadata.json",
                cache_root / reporter / folder / "CasesMetadata.json", pacer,
            )
            if not isinstance(cases, list):
                continue
            for case in cases:
                if done():
                    break
                if (case.get("jurisdiction") or {}).get("name_long") != args.state:
                    continue
                case_id = _citation(case)
                file_name = case.get("file_name")
                if not case_id or case_id in seen or not file_name:
                    continue
                case_url = f"{BUCKET}/{reporter}/{folder}/cases/{file_name}.json"
                data = _cached_json(
                    case_url,
                    cache_root / reporter / folder / "cases" / f"{file_name}.json", pacer,
                )
                if not isinstance(data, dict):
                    continue
                opinions = (data.get("casebody") or {}).get("opinions") or []
                majority = "\n\n".join(
                    o.get("text") or "" for o in opinions if o.get("type") == "majority"
                )
                if not majority.strip():
                    continue
                lowered = majority.lower()
                seed = next(
                    (s for s in seeds if counts[s] < args.per_seed and s in lowered), None
                )
                if seed is None:
                    continue
                chunks = [
                    ("majority" if o.get("type") == "majority" else "separate", text)
                    for o in opinions for text in chunk_opinion(o.get("text") or "")
                ]
                if not chunks:
                    continue
                counts[seed] += 1
                seen.add(case_id)
                for index, (section, text) in enumerate(chunks):
                    rows.append(
                        {
                            "passage_id": hashlib.sha1(
                                f"{case_id}:{index}".encode("utf-8")).hexdigest()[:12],
                            "case_id": case_id,
                            "case_title": case.get("name_abbreviation") or "",
                            "court": (case.get("court") or {}).get("name") or "",
                            "date": case.get("decision_date") or "",
                            "source_url": case_url,
                            "seed": seed,
                            "section": section,
                            "text": text,
                            "jurisdiction": args.state,
                        }
                    )
    return rows, len(seen), counts


def _write_outputs(out_dir: str | Path, rows: list[dict[str, Any]]) -> None:
    out = Path(out_dir)
    out.mkdir(parents=True, exist_ok=True)
    with (out / "passages.jsonl").open("w", encoding="utf-8") as handle:
        for row in rows:
            handle.write(json.dumps(row, ensure_ascii=False) + "\n")
    split = {row["case_id"]: "test" for row in rows}
    (out / "split.json").write_text(json.dumps(split, ensure_ascii=False), encoding="utf-8")

def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--state", required=True, help="exact jurisdiction name_long")
    parser.add_argument("--reporters", required=True, help="comma-separated reporters")
    parser.add_argument("--seeds", required=True, help="one seed phrase per line")
    parser.add_argument("--per-seed", type=int, default=2)
    parser.add_argument("--max-cases", type=int, default=40)
    parser.add_argument("--min-year", type=int, default=2005)
    parser.add_argument("--out", required=True, help="output directory")
    parser.add_argument("--cache-dir", help="defaults to <out>/cache")
    parser.add_argument("--delay", type=float, default=0.2)
    args = parser.parse_args(argv)

    rows, kept, counts = _collect(args)
    _write_outputs(args.out, rows)
    print(f"cases kept: {kept}")
    print(f"passages written: {len(rows)}")
    for seed in _read_seeds(args.seeds):
        print(f"{seed}: {counts[seed]}")
    return 0

if __name__ == "__main__":
    raise SystemExit(main())
