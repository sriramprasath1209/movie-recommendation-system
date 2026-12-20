"""Thread-safe, memory-mapped MovieRecommender engine with background loading."""

from __future__ import annotations

import json
import logging
import threading
import time
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd

from recommender.exceptions import (
    InvalidQueryError,
    ModelLoadError,
    ModelNotReadyError,
)
from recommender.links import (
    build_google_search_url,
    build_imdb_url,
    build_poster_url,
)
from recommender.matching import TitleMatcher

logger = logging.getLogger(__name__)

REQUIRED_ARTIFACT_FILES: tuple[str, ...] = (
    "config.json",
    "title_to_idx.json",
    "movie_metadata.parquet",
    "neighbors_idx.npy",
    "neighbors_scores.npy",
)

REQUIRED_METADATA_COLUMNS: tuple[str, ...] = (
    "title",
    "year",
    "genres",
    "rating",
    "poster_path",
)


@dataclass
class ModelStatus:
    """Observable loading status exposed through ``/api/model-status/``."""

    status: str = "loading"  # "loading" | "ready" | "error"
    progress: int = 0
    movies: int = 0
    message: str = "Initialising recommendation engine..."
    error: str | None = None

    def to_dict(self) -> dict[str, Any]:
        """Return a JSON-serialisable dictionary matching the API contract."""
        payload = asdict(self)
        if payload["error"] is None:
            payload.pop("error")
        return payload


class MovieRecommender:
    """Loads precomputed recommender artifacts once per process and serves top-N recommendations."""

    def __init__(self, model_dir: Path | str) -> None:
        self.model_dir = Path(model_dir)
        self._lock = threading.RLock()
        self._status = ModelStatus()

        self._config: dict[str, Any] = {}
        self._metadata: pd.DataFrame | None = None
        self._neighbors_idx: np.ndarray | None = None
        self._neighbors_scores: np.ndarray | None = None
        self._matcher: TitleMatcher | None = None
        self._ready = False
        self._load_thread: threading.Thread | None = None

    @property
    def is_ready(self) -> bool:
        """Return True once all artifacts have been validated and loaded."""
        with self._lock:
            return self._ready

    def get_status(self) -> dict[str, Any]:
        """Return a thread-safe snapshot of the current model status."""
        with self._lock:
            return self._status.to_dict()

    def _update_status(
        self,
        *,
        status: str,
        progress: int,
        message: str,
        movies: int = 0,
        error: str | None = None,
    ) -> None:
        with self._lock:
            self._status = ModelStatus(
                status=status,
                progress=max(0, min(100, int(progress))),
                movies=int(movies),
                message=message,
                error=error,
            )

    def start_background_load(self) -> None:
        """Start asynchronous artifact loading exactly once on a daemon thread."""
        with self._lock:
            if self._load_thread is not None and self._load_thread.is_alive():
                return
            if self._ready:
                return
            self._update_status(
                status="loading",
                progress=5,
                message="Starting background model loader...",
            )
            self._load_thread = threading.Thread(
                target=self._safe_load,
                name="movie-recommender-loader",
                daemon=True,
            )
            self._load_thread.start()

    def wait_until_ready(self, timeout: float = 30.0) -> bool:
        """Block up to ``timeout`` seconds for background loading to complete."""
        thread = self._load_thread
        if thread is not None:
            thread.join(timeout=timeout)
        return self.is_ready

    def _safe_load(self) -> None:
        """Run ``load()`` inside a background thread, capturing errors cleanly."""
        try:
            self.load()
        except Exception as exc:
            logger.exception("Failed to load recommender model from %s", self.model_dir)
            self._update_status(
                status="error",
                progress=0,
                movies=0,
                message="Model failed to load. Check server configuration and MODEL_DIR.",
                error=str(exc),
            )

    def _missing_file_error(self, missing: list[str]) -> ModelLoadError:
        files_text = ", ".join(missing)
        return ModelLoadError(
            f"Model directory '{self.model_dir}' is missing required file(s): {files_text}. "
            "Set MODEL_DIR to a valid directory or generate artifacts with: "
            "python training/train.py --csv data/raw/<dataset>.csv --min-votes high "
            f"--output {self.model_dir}"
        )

    def load(self) -> None:
        """Synchronously load and validate all model artifacts using read-only mmap."""
        start_time = time.perf_counter()
        logger.info("Loading recommender model from %s", self.model_dir)

        self._update_status(
            status="loading",
            progress=10,
            message="Validating model directory...",
        )

        if not self.model_dir.exists() or not self.model_dir.is_dir():
            err = ModelLoadError(
                f"Invalid MODEL_DIR '{self.model_dir}': directory does not exist. "
                "Create it by running: python training/train.py --csv data/raw/<dataset>.csv "
                f"--min-votes high --output {self.model_dir}"
            )
            self._update_status(
                status="error",
                progress=0,
                message="Configured model directory does not exist.",
                error=str(err),
            )
            raise err

        missing = [name for name in REQUIRED_ARTIFACT_FILES if not (self.model_dir / name).is_file()]
        if missing:
            err = self._missing_file_error(missing)
            self._update_status(
                status="error",
                progress=0,
                message="Model directory is incomplete.",
                error=str(err),
            )
            raise err

        # 1. Load config.json
        self._update_status(status="loading", progress=25, message="Reading model configuration...")
        try:
            with (self.model_dir / "config.json").open("r", encoding="utf-8") as fh:
                config = json.load(fh)
        except (OSError, json.JSONDecodeError) as exc:
            raise ModelLoadError(f"Corrupt config.json in '{self.model_dir}': {exc}") from exc

        try:
            expected_movies = int(config["movie_count"])
            expected_top_k = int(config["top_k"])
        except (KeyError, TypeError, ValueError) as exc:
            raise ModelLoadError(
                f"config.json in '{self.model_dir}' must define integer 'movie_count' and 'top_k'."
            ) from exc

        if expected_movies < 2 or expected_top_k < 1:
            raise ModelLoadError(
                f"Invalid dimensions in config.json: movie_count={expected_movies}, top_k={expected_top_k}."
            )

        # 2. Load title_to_idx.json
        self._update_status(status="loading", progress=40, message="Loading title index...")
        try:
            with (self.model_dir / "title_to_idx.json").open("r", encoding="utf-8") as fh:
                title_to_idx = json.load(fh)
            if not isinstance(title_to_idx, dict) or not title_to_idx:
                raise ValueError("title_to_idx.json must be a non-empty JSON object.")
        except (OSError, json.JSONDecodeError, ValueError) as exc:
            raise ModelLoadError(f"Corrupt title_to_idx.json in '{self.model_dir}': {exc}") from exc

        # 3. Load movie_metadata.parquet
        self._update_status(status="loading", progress=60, message="Loading movie metadata...")
        try:
            metadata = pd.read_parquet(self.model_dir / "movie_metadata.parquet")
        except Exception as exc:
            raise ModelLoadError(
                f"Failed to read movie_metadata.parquet in '{self.model_dir}': {exc}"
            ) from exc

        missing_cols = [col for col in REQUIRED_METADATA_COLUMNS if col not in metadata.columns]
        if missing_cols:
            raise ModelLoadError(
                f"movie_metadata.parquet is missing required column(s): {', '.join(missing_cols)}."
            )
        if len(metadata) != expected_movies:
            raise ModelLoadError(
                f"Metadata row count ({len(metadata)}) does not match config.json movie_count ({expected_movies})."
            )

        # 4. Memory-map neighbour arrays (read-only)
        self._update_status(
            status="loading",
            progress=80,
            message="Memory-mapping similarity index...",
        )
        try:
            neighbors_idx = np.load(self.model_dir / "neighbors_idx.npy", mmap_mode="r")
            neighbors_scores = np.load(self.model_dir / "neighbors_scores.npy", mmap_mode="r")
        except Exception as exc:
            raise ModelLoadError(
                f"Failed to memory-map neighbour arrays in '{self.model_dir}': {exc}"
            ) from exc

        expected_shape = (expected_movies, expected_top_k)
        if neighbors_idx.shape != expected_shape:
            raise ModelLoadError(
                f"neighbors_idx.npy shape {neighbors_idx.shape} does not match expected {expected_shape}."
            )
        if neighbors_scores.shape != expected_shape:
            raise ModelLoadError(
                f"neighbors_scores.npy shape {neighbors_scores.shape} does not match expected {expected_shape}."
            )
        if not np.issubdtype(neighbors_idx.dtype, np.integer):
            raise ModelLoadError(f"neighbors_idx.npy must have integer dtype, got {neighbors_idx.dtype}.")
        if not np.issubdtype(neighbors_scores.dtype, np.floating):
            raise ModelLoadError(
                f"neighbors_scores.npy must have floating dtype, got {neighbors_scores.dtype}."
            )

        # Build fast lookup matcher
        self._update_status(status="loading", progress=92, message="Building search matcher...")
        display_titles = metadata["title"].astype(str).tolist()
        matcher = TitleMatcher(title_to_idx=title_to_idx, display_titles=display_titles)

        elapsed_ms = (time.perf_counter() - start_time) * 1000
        with self._lock:
            self._config = config
            self._metadata = metadata
            self._neighbors_idx = neighbors_idx
            self._neighbors_scores = neighbors_scores
            self._matcher = matcher
            self._ready = True
            self._status = ModelStatus(
                status="ready",
                progress=100,
                movies=expected_movies,
                message=f"Ready ({expected_movies:,} movies loaded in {elapsed_ms:.0f} ms).",
            )

        logger.info(
            "Model ready: %d movies, top_k=%d, svd=%s, elapsed=%.1f ms",
            expected_movies,
            expected_top_k,
            config.get("svd_components"),
            elapsed_ms,
        )

    def _ensure_ready(self) -> None:
        with self._lock:
            if self._status.status == "error":
                raise ModelLoadError(self._status.error or self._status.message)
            if not self._ready or self._metadata is None or self._matcher is None:
                raise ModelNotReadyError("The recommendation model is still loading. Please retry shortly.")

    def _serialize_movie(
        self,
        idx: int,
        *,
        rank: int | None = None,
        similarity_score: float | None = None,
    ) -> dict[str, Any]:
        assert self._metadata is not None
        row = self._metadata.iloc[idx]

        title = str(row["title"])
        raw_year = row.get("year")
        year = int(raw_year) if raw_year is not None and not pd.isna(raw_year) and int(raw_year) > 0 else None

        raw_rating = row.get("rating")
        rating = round(float(raw_rating), 1) if raw_rating is not None and not pd.isna(raw_rating) else 0.0

        raw_votes = row.get("vote_count", 0)
        vote_count = int(raw_votes) if raw_votes is not None and not pd.isna(raw_votes) else 0

        genres_text = str(row.get("genres") or "").strip()
        genres = [g.strip() for g in genres_text.split(",") if g.strip()]

        studios_text = str(row.get("studios") or "").strip()
        studios = [s.strip() for s in studios_text.split(",") if s.strip()]

        director_text = str(row.get("director") or "").strip()
        directors = [d.strip() for d in director_text.split(",") if d.strip()]

        cast_text = str(row.get("cast") or "").strip()
        cast_members = [a.strip() for a in cast_text.split(",") if a.strip()]

        poster_path = str(row.get("poster_path") or "").strip()
        imdb_id = str(row.get("imdb_id") or "").strip()
        overview = str(row.get("overview") or "").strip()

        movie: dict[str, Any] = {
            "title": title,
            "year": year,
            "rating": rating,
            "vote_count": vote_count,
            "genres": genres,
            "genres_display": ", ".join(genres),
            "studios": studios,
            "studios_display": ", ".join(studios[:2]),
            "directors": directors,
            "director_display": ", ".join(directors[:2]),
            "cast": cast_members,
            "cast_display": ", ".join(cast_members[:3]),
            "overview": overview,
            "poster_url": build_poster_url(poster_path),
            "google_url": build_google_search_url(title, year),
            "imdb_url": build_imdb_url(title, imdb_id=imdb_id, year=year),
            "has_poster": bool(poster_path),
            "has_imdb_id": bool(imdb_id),
        }

        if rank is not None:
            movie["rank"] = int(rank)
        if similarity_score is not None:
            clamped = max(0.0, min(1.0, float(similarity_score)))
            movie["similarity_raw"] = round(float(similarity_score), 4)
            movie["similarity"] = round(clamped * 100, 1)
            movie["similarity_int"] = round(clamped * 100)

        return movie

    def search_titles(self, query: str, limit: int = 8) -> list[dict[str, Any]]:
        """Return up to ``limit`` autocomplete suggestions for ``query``."""
        self._ensure_ready()
        assert self._matcher is not None
        cleaned = (query or "").strip()
        if not cleaned:
            return []

        raw_matches = self._matcher.search(cleaned, limit=limit)
        suggestions: list[dict[str, Any]] = []
        assert self._metadata is not None
        for item in raw_matches:
            idx = int(item["idx"])
            row = self._metadata.iloc[idx]
            raw_year = row.get("year")
            year = int(raw_year) if raw_year is not None and not pd.isna(raw_year) else None
            raw_rating = row.get("rating")
            rating = round(float(raw_rating), 1) if raw_rating is not None and not pd.isna(raw_rating) else 0.0
            suggestions.append(
                {
                    "title": str(item["title"]),
                    "year": year,
                    "rating": rating,
                    "match_type": str(item["match_type"]),
                }
            )
        return suggestions

    def recommend(self, title: str, n: int = 15) -> dict[str, Any]:
        """Return the top ``n`` content-similar movies for ``title``."""
        self._ensure_ready()
        cleaned = (title or "").strip()
        if len(cleaned) < 2:
            raise InvalidQueryError("Please enter at least 2 characters of a movie title.")

        assert self._matcher is not None
        assert self._neighbors_idx is not None
        assert self._neighbors_scores is not None

        match = self._matcher.resolve(cleaned)
        limit = max(1, min(int(n), int(self._neighbors_idx.shape[1])))

        neighbor_indices = self._neighbors_idx[match.idx, :limit]
        neighbor_scores = self._neighbors_scores[match.idx, :limit]

        recommendations = [
            self._serialize_movie(
                int(nbr_idx),
                rank=rank,
                similarity_score=float(score),
            )
            for rank, (nbr_idx, score) in enumerate(zip(neighbor_indices, neighbor_scores, strict=True), start=1)
        ]

        query_movie = self._serialize_movie(match.idx)
        return {
            "query": cleaned,
            "matched_title": match.matched_title,
            "match_type": match.match_type,
            "did_you_mean": match.alternatives,
            "query_movie": query_movie,
            "count": len(recommendations),
            "recommendations": recommendations,
        }

    def get_config(self) -> dict[str, Any]:
        """Return a copy of the loaded model configuration."""
        with self._lock:
            return dict(self._config)


# Process-wide singleton instance.
_INSTANCE_LOCK = threading.Lock()
_RECOMMENDER: MovieRecommender | None = None


def get_recommender(model_dir: Path | str | None = None) -> MovieRecommender:
    """Return the process-wide ``MovieRecommender`` singleton."""
    global _RECOMMENDER
    with _INSTANCE_LOCK:
        if _RECOMMENDER is None:
            from django.conf import settings

            resolved_dir = Path(model_dir) if model_dir is not None else Path(settings.MODEL_DIR)
            _RECOMMENDER = MovieRecommender(resolved_dir)
        return _RECOMMENDER


def reset_recommender(model_dir: Path | str | None = None) -> MovieRecommender:
    """Replace the global singleton (primarily useful in automated tests)."""
    global _RECOMMENDER
    with _INSTANCE_LOCK:
        from django.conf import settings

        resolved_dir = Path(model_dir) if model_dir is not None else Path(settings.MODEL_DIR)
        _RECOMMENDER = MovieRecommender(resolved_dir)
        return _RECOMMENDER
