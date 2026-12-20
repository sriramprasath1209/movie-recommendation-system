"""External URL builders for TMDB posters, Google search, and IMDb links."""

from __future__ import annotations

import re
from urllib.parse import quote_plus

TMDB_POSTER_BASE_URL = "https://image.tmdb.org/t/p/w500"
PLACEHOLDER_POSTER_STATIC_PATH = "/static/recommender/img/placeholder-poster.svg"
_IMDB_ID_RE = re.compile(r"^tt\d{5,10}$")


def build_poster_url(
    poster_path: str | None,
    placeholder_url: str = PLACEHOLDER_POSTER_STATIC_PATH,
) -> str:
    """Build a TMDB poster URL or return the local SVG placeholder when missing."""
    if not poster_path:
        return placeholder_url

    cleaned = str(poster_path).strip()
    if not cleaned or cleaned.lower() in {"nan", "none", "null"}:
        return placeholder_url

    if cleaned.startswith(("https://", "http://")):
        return cleaned

    if not cleaned.startswith("/"):
        cleaned = f"/{cleaned}"

    return f"{TMDB_POSTER_BASE_URL}{cleaned}"


def build_google_search_url(title: str, year: int | None = None) -> str:
    """Build a Google search URL targeting the film's title and release year."""
    terms = [str(title).strip()]
    if year and int(year) > 0:
        terms.append(str(int(year)))
    terms.append("movie")
    return f"https://www.google.com/search?q={quote_plus(' '.join(terms))}"


def build_imdb_url(
    title: str,
    imdb_id: str | None = None,
    year: int | None = None,
) -> str:
    """Build a direct IMDb title URL when ``imdb_id`` is valid, else an IMDb search URL."""
    cleaned_id = str(imdb_id or "").strip()
    if _IMDB_ID_RE.match(cleaned_id):
        return f"https://www.imdb.com/title/{cleaned_id}/"

    terms = [str(title).strip()]
    if year and int(year) > 0:
        terms.append(str(int(year)))
    return f"https://www.imdb.com/find/?q={quote_plus(' '.join(terms))}&s=tt&ttype=ft"
