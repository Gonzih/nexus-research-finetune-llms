"""Safety filtering utilities used across the orchestration layer."""
from __future__ import annotations

SAFETY_KEYWORDS = {
    "hate": ["slur", "genocide"],
    "sexual": ["explicit", "minor"],
}


def passes_safety(text: str) -> bool:
    """Return True if text is considered safe (very naive keyword scan)."""
    lowered = text.lower()
    return not any(bad in lowered for bad_list in SAFETY_KEYWORDS.values() for bad in bad_list)