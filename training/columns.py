"""Centralised column mapping and training constants for TMDB-shaped CSV datasets.

Adjust ``COLUMN_ALIASES`` when adapting the pipeline to alternative TMDB CSV exports
so no other module hardcodes raw column names.
"""

from __future__ import annotations

from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parent.parent
DEFAULT_OUTPUT_DIR = PROJECT_ROOT / "demo_model"

MIN_VOTES_PRESETS: dict[str, int] = {
    "low": 5,
    "medium": 50,
    "high": 500,
}

DEFAULT_MIN_VOTES_TIER = "high"
DEFAULT_MAX_FEATURES = 15_000
DEFAULT_SVD_COMPONENTS = 500
DEFAULT_TOP_K = 50
DEFAULT_CHUNK_SIZE = 1024

# Canonical internal column names mapped to accepted CSV header aliases in priority order.
COLUMN_ALIASES: dict[str, tuple[str, ...]] = {
    "title": ("title", "original_title", "movie_title", "name"),
    "overview": ("overview", "plot", "summary", "description"),
    "tagline": ("tagline", "tag_line"),
    "genres": ("genres", "genre"),
    "keywords": ("keywords", "keyword", "tags"),
    "studios": ("production_companies", "studios", "companies"),
    "countries": ("production_countries", "countries"),
    "director": ("director", "directors"),
    "cast": ("cast", "actors", "stars"),
    "release_date": ("release_date", "released", "release_year"),
    "status": ("status", "release_status"),
    "vote_average": ("vote_average", "rating", "imdb_rating", "score"),
    "vote_count": ("vote_count", "votes", "num_votes"),
    "poster_path": ("poster_path", "poster", "poster_url"),
    "imdb_id": ("imdb_id", "imdb"),
}

REQUIRED_COLUMNS: tuple[str, ...] = (
    "title",
    "overview",
    "genres",
    "vote_average",
    "vote_count",
    "release_date",
    "status",
)

OPTIONAL_COLUMNS: tuple[str, ...] = (
    "tagline",
    "keywords",
    "studios",
    "countries",
    "director",
    "cast",
    "poster_path",
    "imdb_id",
)

METADATA_OUTPUT_COLUMNS: tuple[str, ...] = (
    "title",
    "year",
    "genres",
    "studios",
    "director",
    "cast",
    "rating",
    "vote_count",
    "poster_path",
    "imdb_id",
    "overview",
)


def resolve_column_map(available_columns: list[str]) -> dict[str, str]:
    """Map canonical field names to actual column names present in a CSV header.

    Raises:
        ValueError: If any required canonical column cannot be found.
    """
    normalized_lookup = {col.strip().lower(): col for col in available_columns}
    resolved: dict[str, str] = {}

    for canonical, aliases in COLUMN_ALIASES.items():
        for alias in aliases:
            if alias.lower() in normalized_lookup:
                resolved[canonical] = normalized_lookup[alias.lower()]
                break

    missing_required = [col for col in REQUIRED_COLUMNS if col not in resolved]
    if missing_required:
        raise ValueError(
            f"Input CSV is missing required column(s): {', '.join(missing_required)}. "
            f"Available columns: {', '.join(available_columns)}"
        )

    return resolved
