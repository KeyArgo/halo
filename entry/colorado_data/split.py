"""Deterministic case-level train/test split for Colorado passages."""

from __future__ import annotations

import argparse
import hashlib
import json
from pathlib import Path
from typing import Any, Iterable

DEFAULT_SPLIT_SEED = "halo-co-v1"
TEST_FRACTION = 0.15
TARGET_KEYS = {"case_id", "citation", "gold", "holdout_edges"}


def case_bucket(case_id: str, seed: str = DEFAULT_SPLIT_SEED) -> float:
    """Map a case id to a stable value in [0, 1)."""
    digest = hashlib.sha256(f"{seed}:{case_id}".encode("utf-8")).hexdigest()
    return int(digest[:16], 16) / float(1 << 64)


def assign(case_id: str, exclude: set[str]) -> str:
    """Return train, test or excluded for a case id."""
    if case_id in exclude:
        return "excluded"
    return "test" if case_bucket(case_id) < TEST_FRACTION else "train"


def _collect_strings(value: Any, out: set[str]) -> None:
    if isinstance(value, str):
        value = value.strip()
        if value:
            out.add(value)
    elif isinstance(value, (list, tuple, set)):
        for item in value:
            _collect_strings(item, out)
    elif isinstance(value, dict):
        for item in value.values():
            _collect_strings(item, out)


def _walk(value: Any, out: set[str]) -> None:
    if isinstance(value, dict):
        for key, item in value.items():
            if key in TARGET_KEYS:
                _collect_strings(item, out)
            _walk(item, out)
    elif isinstance(value, (list, tuple)):
        for item in value:
            _walk(item, out)


def load_excludes(paths: Iterable[str | Path]) -> set[str]:
    """Read any number of jsonl/txt deny-list files, generously."""
    if isinstance(paths, (str, Path)):
        paths = [paths]
    excluded: set[str] = set()
    for raw_path in paths:
        path = Path(raw_path)
        text = path.read_text(encoding="utf-8")
        stripped = text.strip()
        if not stripped:
            continue

        try:
            whole = json.loads(stripped)
        except json.JSONDecodeError:
            whole = None
        if isinstance(whole, (dict, list)):
            _walk(whole, excluded)
            continue
        if isinstance(whole, str):
            _collect_strings(whole, excluded)
            continue

        for line in text.splitlines():
            line = line.strip()
            if not line or line.startswith("#"):
                continue
            try:
                item = json.loads(line)
            except json.JSONDecodeError:
                excluded.add(line)
                continue
            if isinstance(item, (dict, list)):
                _walk(item, excluded)
            elif isinstance(item, str):
                _collect_strings(item, excluded)
    return excluded


def _read_jsonl(path: str | Path) -> list[dict[str, Any]]:
    rows = []
    with Path(path).open(encoding="utf-8") as handle:
        for line in handle:
            line = line.strip()
            if line:
                rows.append(json.loads(line))
    return rows


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--passages", required=True)
    parser.add_argument("--out", required=True, help="directory or split.json path")
    parser.add_argument("--exclude", nargs="*", default=[])
    args = parser.parse_args(argv)

    case_ids: list[str] = []
    seen: set[str] = set()
    for row in _read_jsonl(args.passages):
        case_id = row.get("case_id")
        if isinstance(case_id, str) and case_id and case_id not in seen:
            seen.add(case_id)
            case_ids.append(case_id)

    excludes = load_excludes(args.exclude)
    mapping = {case_id: assign(case_id, excludes) for case_id in case_ids}

    out_path = Path(args.out)
    if out_path.suffix != ".json":
        out_path = out_path / "split.json"
    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_path.write_text(
        json.dumps(mapping, indent=2, sort_keys=True) + "\n",
        encoding="utf-8",
    )

    counts = {"train": 0, "test": 0, "excluded": 0}
    for split in mapping.values():
        counts[split] = counts.get(split, 0) + 1
    print(
        f"train={counts['train']} test={counts['test']} "
        f"excluded={counts['excluded']} total={len(mapping)}"
    )
    print(f"wrote {out_path}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
