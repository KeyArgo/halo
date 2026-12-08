"""Build a 100-item auto-scored general-chat regression suite.

Expands the 30 auto-scored items from ``general_prompts.jsonl`` to 100 clean,
deterministic items (35 factual, 35 arithmetic, 30 constraint-following) that
score directly with ``entry/colorado_data/general_check.py score``.
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path
from typing import Any

from .general_check import DEFAULT_PROMPTS, build_rows, load_prompts, write_jsonl

EXTRA_FACTUAL: list[tuple[str, str]] = [
    ("What is the capital of France?", "Paris"),
    ("What is the capital of Japan?", "Tokyo"),
    ("What is the capital of Colorado?", "Denver"),
    ("Which planet is closest to the Sun?", "Mercury"),
    ("Which planet is known as the Red Planet?", "Mars"),
    ("What is the chemical symbol for gold?", "Au"),
    ("What is the chemical symbol for sodium?", "Na"),
    ("What gas do plants primarily absorb from the atmosphere for photosynthesis?", "carbon dioxide"),
    ("How many continents are there on Earth?", "7"),
    ("What is the largest ocean on Earth?", "Pacific"),
    ("Who wrote the play Romeo and Juliet?", "Shakespeare"),
    ("Who painted the Mona Lisa?", "Leonardo da Vinci"),
    ("In what year did the United States declare independence?", "1776"),
    ("What is the boiling point of water in degrees Celsius at standard sea-level pressure?", "100"),
    ("What is the freezing point of water in degrees Fahrenheit?", "32"),
    ("How many sides does a hexagon have?", "6"),
    ("How many minutes are in two hours?", "120"),
    ("What organ pumps blood through the human body?", "heart"),
    ("What is the hardest naturally occurring mineral on the Mohs scale?", "diamond"),
    ("Which element has atomic number 1?", "hydrogen"),
    ("What is the tallest mountain above sea level on Earth?", "Everest"),
    ("What currency is used in the United Kingdom?", "pound"),
    ("How many days are in a leap year?", "366"),
    ("What is the square root of 144?", "12"),
    ("What force keeps planets in orbit around the Sun?", "gravity"),
]

EXTRA_ARITHMETIC: list[tuple[str, str]] = [
    ("Compute 17 + 28.", "45"),
    ("Compute 94 - 37.", "57"),
    ("Compute 14 * 6.", "84"),
    ("Compute 144 / 12.", "12"),
    ("Compute 25 * 12.", "300"),
    ("Compute 1000 - 347.", "653"),
    ("Compute 48 + 75 + 27.", "150"),
    ("Compute 19 * 8.", "152"),
    ("Compute 225 / 15.", "15"),
    ("Compute (12 + 8) * 7.", "140"),
    ("Compute 360 / 9.", "40"),
    ("Compute 73 + 89.", "162"),
    ("Compute 512 - 128.", "384"),
    ("Compute 16 * 16.", "256"),
    ("Compute 99 * 3.", "297"),
    ("Compute 450 / 18.", "25"),
    ("Compute 11 * 13.", "143"),
    ("Compute 840 / 7.", "120"),
    ("Compute 65 + 45 - 30.", "80"),
    ("Compute 7 * 8 * 5.", "280"),
    ("Compute 125 * 4.", "500"),
    ("Compute 900 - 456.", "444"),
    ("Compute 32 * 9.", "288"),
    ("Compute 625 / 25.", "25"),
    ("Compute 18 + 24 + 36.", "78"),
]

EXTRA_CONSTRAINTS: list[tuple[str, str]] = [
    ("Write one sentence about rain using only lowercase letters.", "all_lowercase"),
    ("Describe a quiet library using only lowercase letters.", "all_lowercase"),
    ("List three steps for making tea as exactly 3 bullet points.", "exactly_3_bullets"),
    ("List three things to pack for a hike as exactly 3 bullet points.", "exactly_3_bullets"),
    ("Give a two-word title for a story about a lighthouse.", "two_word_title"),
    ("Give a two-word title for a book about baking bread.", "two_word_title"),
    ("Explain what a compass does in 10 words or fewer.", "max_10_words"),
    ("Describe winter in 10 words or fewer.", "max_10_words"),
    ("Answer why leaves fall in autumn, starting your reply with the word Because.", "starts_with_because"),
    ("Answer why oceans are salty, starting your reply with the word Because.", "starts_with_because"),
    ("Write two short sentences about coffee without using any commas.", "no_commas"),
    ("Describe a bicycle without using any commas.", "no_commas"),
    ("Explain what gravity is in exactly one sentence.", "exactly_one_sentence"),
    ("Explain what photosynthesis is in exactly one sentence.", "exactly_one_sentence"),
    ("Ask a polite question about store hours, ending with a question mark.", "ends_with_question_mark"),
    ("Ask about tomorrow's weather, ending with a question mark.", "ends_with_question_mark"),
    ("Write a short sentence that contains the word banana exactly once.", "contains_exactly_one_banana"),
    ("Write a recipe tip that contains the word banana exactly once.", "contains_exactly_one_banana"),
    ("Write a short greeting using only uppercase letters.", "uppercase_only"),
    ("Write a three-word warning sign using only uppercase letters.", "uppercase_only"),
]


def build_100_items() -> list[dict[str, Any]]:
    base_items = [
        it for it in load_prompts(DEFAULT_PROMPTS)
        if it.get("kind") in ("factual", "arithmetic", "constraint")
    ]
    items = list(base_items)
    for i, (p, e) in enumerate(EXTRA_FACTUAL, start=1):
        items.append({"id": f"gen100-fact-{i:02d}", "kind": "factual", "prompt": p, "expect": e})
    for i, (p, e) in enumerate(EXTRA_ARITHMETIC, start=1):
        items.append({"id": f"gen100-arith-{i:02d}", "kind": "arithmetic", "prompt": p, "expect": e})
    for i, (p, e) in enumerate(EXTRA_CONSTRAINTS, start=1):
        items.append({"id": f"gen100-cons-{i:02d}", "kind": "constraint", "prompt": p, "expect": e})
    return items


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out", required=True, help="Output eval_modal rows JSONL path")
    parser.add_argument("--prompts-out", help="Optional prompts-only JSONL path")
    args = parser.parse_args(argv)

    items = build_100_items()
    write_jsonl(args.out, build_rows(items))
    if args.prompts_out:
        write_jsonl(args.prompts_out, items)
    print(f"wrote {len(items)} auto-scored general-chat rows to {args.out}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
