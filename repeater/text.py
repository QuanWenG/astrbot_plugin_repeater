from __future__ import annotations

import re
from functools import lru_cache
from typing import Any, Iterable

try:
    import jieba.analyse as jieba_analyse
except ImportError:  # pragma: no cover - AstrBot ships jieba.
    jieba_analyse = None

URL_RE = re.compile(r"(?:https?://|www\.|(?:[a-zA-Z0-9-]+\.)+(?:com|cn|net|org|io)\b)", re.I)
CONTROL_RE = re.compile(r"[\x00-\x08\x0b\x0c\x0e-\x1f\x7f]")


def is_plain_components(components: Iterable[Any]) -> bool:
    components = list(components)
    return bool(components) and all(item.__class__.__name__ == "Plain" for item in components)


def normalize_text(text: str) -> str:
    return " ".join(text.strip().split())


def safe_text(text: str, components: Iterable[Any], *, is_wake: bool, min_length: int, max_length: int) -> str | None:
    if is_wake or not is_plain_components(components):
        return None
    raw = text.strip()
    if "\n" in raw or "\r" in raw or CONTROL_RE.search(raw):
        return None
    normalized = normalize_text(raw)
    if not min_length <= len(normalized) <= max_length:
        return None
    if normalized.startswith("/") or "@" in normalized or "＠" in normalized or URL_RE.search(normalized):
        return None
    return normalized


@lru_cache(maxsize=8192)
def extract_keywords(text: str) -> str:
    if jieba_analyse is not None:
        tags = jieba_analyse.extract_tags(text, topK=2)
        if tags:
            return " ".join(tags)
    compact = re.sub(r"\s+", "", text).lower()
    return compact[:24] or text.lower()


def should_skip_context_lookup(plain_text: str, keywords: str) -> bool:
    """Match Pallas' noise gate before querying learned context."""
    plain = plain_text.strip()
    if not plain:
        return True
    keyword_count = len([item for item in keywords.split() if item])
    if keyword_count == 0:
        return len(plain) <= 4
    if keyword_count == 1:
        return len(plain) <= 2
    return False

