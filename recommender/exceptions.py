"""Custom exception hierarchy for the movie recommender service."""

from __future__ import annotations


class RecommenderError(Exception):
    """Base exception for recommender errors."""


class ModelNotReadyError(RecommenderError):
    """Raised when a recommendation or search request arrives while the model is loading."""


class ModelLoadError(RecommenderError):
    """Raised when model artifacts are missing, corrupt, or inconsistent with config.json."""


class InvalidQueryError(RecommenderError):
    """Raised when a user supplies an empty or overly short movie query."""


class MovieNotFoundError(RecommenderError):
    """Raised when no movie matches the requested title."""

    def __init__(self, query: str, suggestions: list[str] | None = None) -> None:
        self.query = query
        self.suggestions = suggestions or []
        super().__init__(f"No matching movie found for query: {query!r}")
