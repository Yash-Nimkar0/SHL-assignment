"""Loads the SHL catalog and is the only place that turns names into recommendations.

The model never writes a URL or a test type. It returns assessment names; this module
looks them up, so anything that is not in the catalog cannot reach the response.
"""

import json
import re
from dataclasses import dataclass
from pathlib import Path

CATALOG_PATH = Path(__file__).resolve().parent.parent / "data" / "shl_product_catalog.json"

TYPE_CODES = {
    "Ability & Aptitude": "A",
    "Biodata & Situational Judgment": "B",
    "Competencies": "C",
    "Development & 360": "D",
    "Assessment Exercises": "E",
    "Knowledge & Skills": "K",
    "Personality & Behavior": "P",
    "Simulations": "S",
}

UNKNOWN_DURATIONS = {"", "-", "TBC", "N/A", "0 minutes"}
# The catalog shortens some words. The model often writes them in full.
ABBREVIATIONS = {"manufac": "manufacturing", "indust": "industrial", "serv": "service"}
# Short names that users and the model use for one specific product.
ALIASES = {
    "opq": "Occupational Personality Questionnaire OPQ32r",
    "opq32r": "Occupational Personality Questionnaire OPQ32r",
    "gsa": "Global Skills Assessment",
    "dsi": "Dependability and Safety Instrument (DSI)",
    "mq": "Motivation Questionnaire MQM5",
    "mqm5": "Motivation Questionnaire MQM5",
    # The older product is called "Verify - G+" exactly; anything looser means the current one.
    "verifyg+": "SHL Verify Interactive G+",
    "shlverifyg+": "SHL Verify Interactive G+",
    "numericalreasoning": "SHL Verify Interactive – Numerical Reasoning",
    "deductivereasoning": "SHL Verify Interactive – Deductive Reasoning",
    "inductivereasoning": "SHL Verify Interactive - Inductive Reasoning",
}
URL_PATTERN = re.compile(r"https?://[^\s<>()\[\]|\"']+")


@dataclass(frozen=True)
class Assessment:
    name: str
    url: str
    test_type: str
    duration: str
    job_levels: tuple[str, ...]
    languages: tuple[str, ...]
    adaptive: bool
    description: str

    def prompt_line(self) -> str:
        """One compact record for the system prompt."""
        return " | ".join([
            self.name,
            self.test_type,
            self.duration or "duration not listed",
            "levels: " + (", ".join(self.job_levels) or "not listed"),
            "languages: " + (", ".join(self.languages) or "not listed"),
            "adaptive" if self.adaptive else "not adaptive",
            self.description,
        ])


def normalize(name: str) -> str:
    """Ignore case, punctuation, dash style and known abbreviations when comparing names."""
    words = re.findall(r"[a-z0-9+#]+", name.casefold())
    return "".join(ABBREVIATIONS.get(word, word) for word in words)


class Catalog:
    def __init__(self, path: Path = CATALOG_PATH):
        records = json.loads(path.read_text(encoding="utf-8"), strict=False)
        self.items = [self._parse(record) for record in records]
        self._by_url = {item.url: item for item in self.items}
        self._by_exact_name = {item.name: item for item in self.items}
        self._by_name = {normalize(item.name): item for item in self.items}

    @staticmethod
    def _parse(record: dict) -> Assessment:
        duration = record["duration"].strip()
        return Assessment(
            name=record["name"].strip(),
            url=record["link"],
            test_type=", ".join(dict.fromkeys(TYPE_CODES[key] for key in record["keys"])),
            duration="" if duration in UNKNOWN_DURATIONS else duration,
            job_levels=tuple(record["job_levels"]),
            languages=tuple(record["languages"]),
            adaptive=record["adaptive"] == "yes",
            description=" ".join(record["description"].split()),
        )

    def find(self, name: str) -> Assessment | None:
        """Look up a name. It may be a known short name or differ by an "SHL" prefix or "(New)" suffix."""
        if name in self._by_exact_name:
            return self._by_exact_name[name]
        key = normalize(ALIASES.get(normalize(name), name))
        bare = key.removeprefix("shl")
        options = (key, key + "new", bare, bare + "new")
        return next((self._by_name[o] for o in options if o in self._by_name), None)

    def resolve(self, names: list[str], limit: int = 10) -> list[Assessment]:
        """Known assessments only, in the given order, without duplicates."""
        found = (self.find(name) for name in names)
        return list(dict.fromkeys(item for item in found if item))[:limit]

    def in_text(self, text: str) -> list[Assessment]:
        """Assessments whose catalog URL appears in the text, in order."""
        urls = (url.rstrip(".,;:") for url in URL_PATTERN.findall(text))
        return list(dict.fromkeys(self._by_url[url] for url in urls if url in self._by_url))
