"""Local deterministic providers. No external APIs, no LLM calls.

These are stand-ins for real model endpoints behind a gateway: they honour
the same provider contract (name, tasks, run(task, text) -> str) so routing,
fallback, caching and accounting can be exercised end to end.
"""
from __future__ import annotations

import re
from collections import Counter

_SENTENCE_RE = re.compile(r"[^.!?]+[.!?]?")
_WORD_RE = re.compile(r"[a-z0-9']+")

STOPWORDS = {
    "the", "a", "an", "and", "or", "but", "of", "to", "in", "on", "for",
    "with", "is", "are", "was", "were", "be", "been", "it", "its", "this",
    "that", "as", "at", "by", "from", "has", "have", "had", "not", "no",
}


def split_sentences(text: str) -> list[str]:
    return [s.strip() for s in _SENTENCE_RE.findall(text) if s.strip()]


def words(text: str) -> list[str]:
    return _WORD_RE.findall(text.lower())


class ProviderError(Exception):
    pass


class BaseProvider:
    name = "base"
    tasks: tuple[str, ...] = ()

    def run(self, task: str, text: str) -> str:  # pragma: no cover
        raise NotImplementedError


class ExtractiveSummarizer(BaseProvider):
    """Frequency-scored extractive summarizer.

    Scores each sentence by the summed frequency of its non-stopwords in the
    document, keeps the top ``max_sentences``, and returns them in their
    original order. Every output sentence is verbatim from the input.
    """

    name = "extractive-summarizer"
    tasks = ("summarize",)

    def __init__(self, max_sentences: int = 2):
        self.max_sentences = max_sentences

    def run(self, task: str, text: str) -> str:
        if task not in self.tasks:
            raise ProviderError(f"{self.name} does not support task {task!r}")
        sentences = split_sentences(text)
        if not sentences:
            return ""
        if len(sentences) <= self.max_sentences:
            return " ".join(sentences)
        freq = Counter(w for w in words(text) if w not in STOPWORDS)
        scored = []
        for idx, sent in enumerate(sentences):
            score = sum(freq[w] for w in words(sent) if w not in STOPWORDS)
            scored.append((idx, sent, score))
        # Highest score first; ties broken by earliest position (deterministic).
        top = sorted(scored, key=lambda x: (-x[2], x[0]))[: self.max_sentences]
        top_in_order = sorted(top, key=lambda x: x[0])
        return " ".join(sent for _, sent, _ in top_in_order)


class FirstSentenceSummarizer(BaseProvider):
    """Degraded fallback summarizer: returns the first N sentences verbatim."""

    name = "first-sentence-summarizer"
    tasks = ("summarize",)

    def __init__(self, max_sentences: int = 2):
        self.max_sentences = max_sentences

    def run(self, task: str, text: str) -> str:
        if task not in self.tasks:
            raise ProviderError(f"{self.name} does not support task {task!r}")
        return " ".join(split_sentences(text)[: self.max_sentences])


class KeywordClassifier(BaseProvider):
    """Deterministic keyword classifier.

    Counts keyword hits per category; the category with the most hits wins.
    Ties are broken by the fixed category order below, so the same input
    always yields the same label.
    """

    name = "keyword-classifier"
    tasks = ("classify",)

    # Order matters: it is the deterministic tie-break order.
    CATEGORIES: dict[str, tuple[str, ...]] = {
        "finance": ("stock", "market", "bank", "loan", "invest", "revenue",
                    "profit", "budget", "invoice", "payment", "interest"),
        "technology": ("software", "api", "server", "database", "cloud",
                       "kubernetes", "code", "deploy", "model", "data"),
        "health": ("patient", "doctor", "hospital", "treatment", "vaccine",
                   "diagnosis", "clinic", "therapy"),
        "sports": ("game", "team", "player", "score", "season", "coach",
                   "league", "tournament"),
    }

    def run(self, task: str, text: str) -> str:
        if task not in self.tasks:
            raise ProviderError(f"{self.name} does not support task {task!r}")
        tokens = Counter(words(text))
        best_label, best_score = "general", 0
        for label, keywords in self.CATEGORIES.items():
            score = sum(tokens[k] for k in keywords)
            if score > best_score:  # strict > keeps earliest category on ties
                best_label, best_score = label, score
        return best_label


class KeywordFallbackClassifier(BaseProvider):
    """Fallback classifier: first matching keyword in text order wins."""

    name = "keyword-fallback-classifier"
    tasks = ("classify",)

    def run(self, task: str, text: str) -> str:
        if task not in self.tasks:
            raise ProviderError(f"{self.name} does not support task {task!r}")
        lookup = {}
        for label, keywords in KeywordClassifier.CATEGORIES.items():
            for kw in keywords:
                lookup[kw] = label
        for w in words(text):
            if w in lookup:
                return lookup[w]
        return "general"


class FailingProvider(BaseProvider):
    """Provider that always raises - used to exercise fallback in tests/demos."""

    name = "failing-provider"
    tasks = ("summarize", "classify")

    def run(self, task: str, text: str) -> str:
        raise ProviderError("simulated provider failure")
