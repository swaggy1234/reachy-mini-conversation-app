"""Locally indexed, source-attributed PARCS Lab excerpts summarized for visitors."""

from __future__ import annotations
import re
import json
from functools import lru_cache
from collections import Counter
from dataclasses import dataclass
from importlib.resources import files


_STOP = frozenset(
    "a an the about are as at be can could did do does for from how i in is it lab of on or our parcs please "
    "tell that their them these they this to us was we what when where which who why will with would you your".split()
)


def _terms(text: str) -> set[str]:
    words = re.findall(r"[a-z0-9]+", text.lower())
    return {word.removesuffix("s") if len(word) > 4 else word for word in words if word not in _STOP}


@dataclass(frozen=True)
class Source:
    """A short reviewed passage with its original source."""

    id: str
    title: str
    url: str
    topic: str
    terms: str
    text: str


class KnowledgeIndex:
    """Rank passages through a small weighted inverted index."""

    def __init__(self, sources: tuple[Source, ...]) -> None:
        """Index source titles and searchable terms by passage ID."""
        self.sources = {source.id: source for source in sources}
        self.postings: dict[str, set[str]] = {}
        for source in sources:
            for term in _terms(f"{source.title} {source.terms}"):
                self.postings.setdefault(term, set()).add(source.id)

    def search(self, query: str, topic: str | None = None) -> tuple[Source, ...]:
        """Return up to three relevant passages, or no evidence."""
        query_terms = _terms(query)
        counts: Counter[str] = Counter()
        scores: Counter[str] = Counter()
        for term in sorted(query_terms):
            matches = self.postings.get(term, set())
            for source_id in sorted(matches):
                counts[source_id] += 1
                scores[source_id] += 1 / len(matches)  # type: ignore[assignment]  # Counter holds float scores at runtime; only used for ranking
        if not counts:
            return ()
        # A lone incidental keyword in a longer question is weak evidence.
        minimum = 2 if len(query_terms) >= 4 else 1
        ranked = sorted(
            (source_id for source_id in counts if counts[source_id] >= minimum),
            key=lambda source_id: (-(scores[source_id] + 0.2 * (self.sources[source_id].topic == topic)), source_id),
        )
        return tuple(self.sources[source_id] for source_id in ranked[:3])


@lru_cache(maxsize=1)
def load_index() -> KnowledgeIndex:
    """Load the packaged corpus without filesystem writes or network access."""
    text = files("reachy_mini_conversation_app.parcs").joinpath("corpus.json").read_text(encoding="utf-8")
    return KnowledgeIndex(tuple(Source(**row) for row in json.loads(text)))
