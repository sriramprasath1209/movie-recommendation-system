"""Feature extraction, metadata parsing, entity normalisation, and text stemming."""

from __future__ import annotations

import ast
import json
import logging
import re
from collections.abc import Iterable
from functools import lru_cache
from typing import Any

import pandas as pd
from nltk.stem import SnowballStemmer

logger = logging.getLogger(__name__)

_STEMMER = SnowballStemmer("english")
_NON_ALNUM_RE = re.compile(r"[^a-z0-9\s]+")
_MULTI_SPACE_RE = re.compile(r"\s+")
_ENTITY_STRIP_RE = re.compile(r"[^a-z0-9]+")


@lru_cache(maxsize=65_536)
def stem_token(token: str) -> str:
    """Return the Snowball English stem for a single lowercase token, with LRU caching."""
    if not token:
        return ""
    return _STEMMER.stem(token)


def normalize_entity_name(name: str) -> str:
    """Collapse a multi-word studio or country name into a single lowercase token.

    Example:
        "Warner Bros." -> "warnerbros"
        "United States of America" -> "unitedstatesofamerica"
    """
    if not name:
        return ""
    return _ENTITY_STRIP_RE.sub("", name.lower().strip())


_GENRE_CANONICAL_MAP: dict[str, str] = {
    "sci-fi": "science fiction",
    "scifi": "science fiction",
}


def parse_list_field(raw_value: Any) -> list[str]:
    """Safely parse a genre, keyword, studio, country, director, or cast field.

    Supports JSON/Python-literal lists of dicts (with a ``name`` key), lists of strings,
    pipe-separated strings (``"A|B|C"``), and comma-separated strings. Returns an empty
    list for null or unparseable values.
    """
    if raw_value is None or (isinstance(raw_value, float) and pd.isna(raw_value)):
        return []

    if isinstance(raw_value, list):
        return _extract_names_from_sequence(raw_value)

    text = str(raw_value).strip()
    if not text or text.lower() in {"nan", "none", "null", "[]"}:
        return []

    if text.startswith("[") and text.endswith("]"):
        parsed = _try_parse_sequence(text)
        if parsed is not None:
            return _extract_names_from_sequence(parsed)

    # Support pipe-separated fields (e.g. "Action|Crime|Drama") as well as comma-separated.
    separator = "|" if "|" in text else ","
    return [part.strip() for part in text.split(separator) if part.strip()]


def _try_parse_sequence(text: str) -> list[Any] | None:
    """Attempt JSON parsing first, then ``ast.literal_eval`` for Python-style lists."""
    try:
        value = json.loads(text)
        if isinstance(value, list):
            return value
    except (json.JSONDecodeError, TypeError):
        pass

    try:
        value = ast.literal_eval(text)
        if isinstance(value, list):
            return value
    except (ValueError, SyntaxError):
        pass

    return None


def _extract_names_from_sequence(items: Iterable[Any]) -> list[str]:
    """Extract clean non-empty string names from a parsed list of dicts or strings."""
    names: list[str] = []
    for item in items:
        if isinstance(item, dict):
            name = item.get("name")
            if name and str(name).strip():
                names.append(str(name).strip())
        elif item is not None:
            val = str(item).strip()
            if val:
                names.append(val)
    return names


def clean_and_stem_text(text: str) -> str:
    """Lowercase text, strip punctuation, and stem each token using SnowballStemmer."""
    if not text:
        return ""
    cleaned = _NON_ALNUM_RE.sub(" ", text.lower())
    tokens = _MULTI_SPACE_RE.sub(" ", cleaned).strip().split()
    return " ".join(stem_token(tok) for tok in tokens if tok)


def format_display_list(raw_value: Any) -> str:
    """Return a clean comma-separated display string from a raw metadata field."""
    return ", ".join(parse_list_field(raw_value))


def build_feature_text(row: pd.Series) -> str:
    """Build the single combined text document for a movie row.

    Composition order:
    - genres repeated twice (to weight genre similarity higher)
    - keywords
    - studios (normalised to single tokens, e.g. "Warner Bros." -> "warnerbros")
    - countries (normalised to single tokens)
    - plot overview
    - tagline

    All tokens are lowercased, punctuation-cleaned, and stemmed.
    """
    genres = parse_list_field(row.get("genres"))
    normalized_genres = [_GENRE_CANONICAL_MAP.get(g.lower(), g) for g in genres]
    keywords = parse_list_field(row.get("keywords"))
    studios = parse_list_field(row.get("studios"))
    countries = parse_list_field(row.get("countries"))
    directors = parse_list_field(row.get("director"))
    cast_members = parse_list_field(row.get("cast"))

    overview_raw = row.get("overview")
    overview = "" if pd.isna(overview_raw) else str(overview_raw)

    tagline_raw = row.get("tagline")
    tagline = "" if pd.isna(tagline_raw) else str(tagline_raw)

    genre_text = " ".join(normalized_genres)
    keyword_text = " ".join(keywords)
    studio_tokens = [tok for tok in (normalize_entity_name(s) for s in studios) if tok]
    country_tokens = [tok for tok in (normalize_entity_name(c) for c in countries) if tok]
    director_tokens = [tok for tok in (normalize_entity_name(d) for d in directors) if tok]
    cast_tokens = [tok for tok in (normalize_entity_name(a) for a in cast_members) if tok]

    # Repeat cleaned/stemmed genres twice so genre overlap carries extra weight.
    stemmed_genres = clean_and_stem_text(genre_text)
    stemmed_keywords = clean_and_stem_text(keyword_text)
    stemmed_overview = clean_and_stem_text(overview)
    stemmed_tagline = clean_and_stem_text(tagline)

    parts = [
        stemmed_genres,
        stemmed_genres,
        stemmed_keywords,
        " ".join(studio_tokens),
        " ".join(country_tokens),
        " ".join(director_tokens),
        " ".join(cast_tokens),
        stemmed_overview,
        stemmed_tagline,
    ]
    return " ".join(part for part in parts if part)


def build_feature_corpus(df: pd.DataFrame) -> list[str]:
    """Build the list of combined, stemmed feature documents for every row in ``df``."""
    return [build_feature_text(row) for _, row in df.iterrows()]
