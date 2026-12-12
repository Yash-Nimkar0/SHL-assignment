"""Loads the labelled test conversations: SHL's samples and our own role sets."""

import json
import re
from dataclasses import dataclass
from pathlib import Path

from app.catalog import Catalog

ROOT = Path(__file__).resolve().parent.parent
SAMPLES = ROOT / "sample_cases"
ROLES = ROOT / "evals"


@dataclass(frozen=True)
class Sample:
    name: str
    user_turns: list[str]  # The first message, then facts the user can reveal.
    expected_urls: list[str]


def load_samples(catalog: Catalog) -> list[Sample]:
    samples = []
    for path in sorted(SAMPLES.glob("C*.md"), key=lambda p: int(p.stem[1:])):
        text = path.read_text(encoding="utf-8")
        turns = []
        for block in re.findall(r"\*\*User\*\*\s*\n(.*?)\*\*Agent\*\*", text, re.S):
            lines = [line.lstrip("> ").rstrip() for line in block.strip().splitlines()]
            turns.append("\n".join(lines).strip())
        tables = [t for t in re.split(r"### Turn \d+", text) if catalog.in_text(t)]
        samples.append(Sample(path.stem, turns, [i.url for i in catalog.in_text(tables[-1])]))
    return samples


def load_roles(catalog: Catalog, name: str) -> list[Sample]:
    """name is "dev" (used to improve the prompt) or "test" (used only to score it)."""
    samples = []
    for case in json.loads((ROLES / f"roles_{name}.json").read_text(encoding="utf-8")):
        items = catalog.resolve(case["expected"])
        assert len(items) == len(case["expected"]), f"{case['id']} has a label not in the catalog"
        samples.append(Sample(case["id"], [case["first"], *case["facts"]], [i.url for i in items]))
    return samples


def recall_at_5(returned: list[str], expected: list[str]) -> float:
    return len(set(returned[:5]) & set(expected)) / len(expected)
