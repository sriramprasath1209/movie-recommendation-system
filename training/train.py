"""Offline 5-stage training pipeline for the Content-Based Movie Recommendation System.

Stages:
    1. Load: Read a TMDB-shaped CSV and map columns via ``training/columns.py``.
    2. Filter: Released films only, minimum-vote tier, deduplicate titles, drop missing fields.
    3. Features: Build one stemmed text field per film (2x genres, normalised entities).
    4. Vectorise: TF-IDF (1,2-gram) -> TruncatedSVD -> L2 Normalizer.
    5. Neighbours: Chunked cosine top-50 similarity search stored as compact .npy arrays.
"""

from __future__ import annotations

import argparse
import csv
import json
import logging
import pickle
import sys
from datetime import UTC, datetime
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.decomposition import TruncatedSVD
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.preprocessing import Normalizer

PROJECT_ROOT = Path(__file__).resolve().parent.parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from training.columns import (  # noqa: E402
    DEFAULT_CHUNK_SIZE,
    DEFAULT_MAX_FEATURES,
    DEFAULT_MIN_VOTES_TIER,
    DEFAULT_OUTPUT_DIR,
    DEFAULT_SVD_COMPONENTS,
    DEFAULT_TOP_K,
    METADATA_OUTPUT_COLUMNS,
    MIN_VOTES_PRESETS,
    OPTIONAL_COLUMNS,
    resolve_column_map,
)
from training.features import build_feature_corpus, format_display_list  # noqa: E402
from training.neighbours import compute_topk_neighbours  # noqa: E402

logger = logging.getLogger(__name__)


def configure_logging(level: str = "INFO") -> None:
    """Configure structured logging for the training CLI."""
    logging.basicConfig(
        level=getattr(logging, level.upper(), logging.INFO),
        format="%(asctime)s | %(levelname)-8s | %(name)s | %(message)s",
        datefmt="%Y-%m-%d %H:%M:%S",
    )


def load_dataset(csv_path: Path) -> pd.DataFrame:
    """Stage 1: Load a TMDB-shaped CSV, skipping malformed rows and mapping columns."""
    if not csv_path.exists():
        raise FileNotFoundError(f"CSV file not found: {csv_path}")

    skipped_lines: list[int] = []

    def _handle_bad_line(bad_line: list[str]) -> None:
        skipped_lines.append(len(bad_line))
        logger.warning("Skipping malformed CSV row with %d fields.", len(bad_line))
        return None

    logger.info("Loading dataset from %s", csv_path)
    df = pd.read_csv(
        csv_path,
        engine="python",
        on_bad_lines=_handle_bad_line,
        quoting=csv.QUOTE_MINIMAL,
    )

    if skipped_lines:
        logger.warning("Skipped %d malformed CSV row(s) during load.", len(skipped_lines))

    column_map = resolve_column_map(list(df.columns))
    canonical_df = pd.DataFrame()
    for canonical, source_col in column_map.items():
        canonical_df[canonical] = df[source_col]

    for opt_col in OPTIONAL_COLUMNS:
        if opt_col not in canonical_df.columns:
            canonical_df[opt_col] = ""

    logger.info("Loaded %d raw rows across %d mapped columns.", len(canonical_df), len(column_map))
    return canonical_df


def filter_movies(
    df: pd.DataFrame,
    min_votes: int,
    *,
    include_unvoted: bool = False,
) -> pd.DataFrame:
    """Stage 2: Filter to released, well-voted, deduplicated movies with title and overview."""
    initial_count = len(df)
    filtered = df.copy()

    # Coerce key fields safely.
    filtered["title"] = filtered["title"].fillna("").astype(str).str.strip()
    filtered["overview"] = filtered["overview"].fillna("").astype(str).str.strip()
    filtered["status"] = filtered["status"].fillna("").astype(str).str.strip()
    filtered["vote_count"] = pd.to_numeric(filtered["vote_count"], errors="coerce").fillna(0)
    filtered["vote_average"] = pd.to_numeric(filtered["vote_average"], errors="coerce").fillna(0.0)
    parsed_dates = pd.to_datetime(filtered["release_date"], errors="coerce")

    vote_mask = (filtered["vote_count"] >= min_votes) | (
        include_unvoted & (filtered["vote_count"] == 0)
    )

    # Filter rules: released status, valid release date, non-empty title & overview, min votes.
    mask = (
        (filtered["status"].str.lower() == "released")
        & parsed_dates.notna()
        & (filtered["title"] != "")
        & (filtered["overview"] != "")
        & vote_mask
    )
    filtered = filtered.loc[mask].copy()
    filtered["year"] = parsed_dates.loc[mask].dt.year.astype(np.int32)

    # Deduplicate titles case-insensitively, keeping the entry with the most votes.
    filtered["_title_key"] = filtered["title"].str.lower()
    filtered = filtered.sort_values(by="vote_count", ascending=False)
    filtered = filtered.drop_duplicates(subset="_title_key", keep="first")
    filtered = filtered.drop(columns=["_title_key"]).reset_index(drop=True)

    logger.info(
        "Filtered dataset from %d to %d movies (min_votes=%d).",
        initial_count,
        len(filtered),
        min_votes,
    )
    return filtered


def vectorise_and_reduce(
    corpus: list[str],
    max_features: int = DEFAULT_MAX_FEATURES,
    svd_components: int = DEFAULT_SVD_COMPONENTS,
) -> tuple[np.ndarray, TfidfVectorizer, TruncatedSVD]:
    """Stage 4: Fit TF-IDF -> TruncatedSVD -> L2 Normalizer and return dense float32 matrix."""
    if not 100 <= max_features <= 100_000:
        raise ValueError("max_features must be between 100 and 100000.")

    logger.info("Fitting TfidfVectorizer (ngram_range=(1,2), max_features=%d).", max_features)
    vectorizer = TfidfVectorizer(
        ngram_range=(1, 2),
        max_features=max_features,
        stop_words="english",
        sublinear_tf=True,
        min_df=2,
        dtype=np.float32,
    )
    tfidf_matrix = vectorizer.fit_transform(corpus)
    n_samples, n_features = tfidf_matrix.shape
    logger.info("TF-IDF matrix shape: (%d, %d).", n_samples, n_features)

    if n_features < 2:
        raise ValueError("TF-IDF vocabulary is too small to perform dimensionality reduction.")

    effective_components = min(svd_components, n_features - 1, n_samples - 1)
    logger.info("Fitting TruncatedSVD with %d components.", effective_components)
    svd = TruncatedSVD(n_components=effective_components, random_state=42)
    reduced = svd.fit_transform(tfidf_matrix).astype(np.float32, copy=False)

    explained = float(svd.explained_variance_ratio_.sum())
    logger.info("SVD explained variance ratio sum: %.4f.", explained)

    normalizer = Normalizer(copy=False)
    normalized = normalizer.fit_transform(reduced).astype(np.float32, copy=False)
    return normalized, vectorizer, svd


def _safe_str_series(series: pd.Series) -> pd.Series:
    """Convert a pandas Series to clean stripped strings without dtype fillna warnings."""
    return series.where(series.notna(), "").astype(str).str.strip()


def build_metadata_frame(filtered_df: pd.DataFrame) -> pd.DataFrame:
    """Prepare compact, serving-ready metadata dataframe for Parquet serialisation."""
    metadata = pd.DataFrame(
        {
            "title": _safe_str_series(filtered_df["title"]),
            "year": filtered_df["year"].astype(np.int32),
            "genres": filtered_df["genres"].map(format_display_list).astype(str),
            "studios": filtered_df["studios"].map(format_display_list).astype(str),
            "director": filtered_df["director"].map(format_display_list).astype(str),
            "cast": filtered_df["cast"].map(format_display_list).astype(str),
            "rating": filtered_df["vote_average"].astype(np.float32).round(2),
            "vote_count": filtered_df["vote_count"].astype(np.int32),
            "poster_path": _safe_str_series(filtered_df["poster_path"]),
            "imdb_id": _safe_str_series(filtered_df["imdb_id"]),
            "overview": _safe_str_series(filtered_df["overview"]),
        }
    )
    # Normalise literal "nan" strings introduced by upstream CSV exports.
    for col in ("poster_path", "imdb_id", "genres", "studios", "director", "cast", "overview"):
        metadata[col] = metadata[col].replace({"nan": "", "None": "", "null": ""})

    return metadata[list(METADATA_OUTPUT_COLUMNS)]


def save_artifacts(
    output_dir: Path,
    metadata: pd.DataFrame,
    neighbors_idx: np.ndarray,
    neighbors_scores: np.ndarray,
    vectorizer: TfidfVectorizer,
    svd: TruncatedSVD,
    config: dict[str, object],
) -> None:
    """Write compact serving artifacts plus retraining-only pickle artifacts."""
    output_dir.mkdir(parents=True, exist_ok=True)

    parquet_path = output_dir / "movie_metadata.parquet"
    metadata.to_parquet(parquet_path, engine="pyarrow", compression="snappy", index=False)

    np.save(output_dir / "neighbors_idx.npy", neighbors_idx.astype(np.int32, copy=False))
    np.save(output_dir / "neighbors_scores.npy", neighbors_scores.astype(np.float32, copy=False))

    title_to_idx = {str(title).lower(): int(idx) for idx, title in enumerate(metadata["title"])}
    with (output_dir / "title_to_idx.json").open("w", encoding="utf-8") as fh:
        json.dump(title_to_idx, fh, ensure_ascii=False, separators=(",", ":"))

    with (output_dir / "config.json").open("w", encoding="utf-8") as fh:
        json.dump(config, fh, indent=2)

    # Retraining-only artifacts (git-ignored, never loaded during online serving).
    with (output_dir / "tfidf_vectorizer.pkl").open("wb") as fh:
        pickle.dump(vectorizer, fh, protocol=pickle.HIGHEST_PROTOCOL)
    with (output_dir / "svd_model.pkl").open("wb") as fh:
        pickle.dump(svd, fh, protocol=pickle.HIGHEST_PROTOCOL)

    logger.info("Saved all artifacts to %s", output_dir)


def run_training_pipeline(
    csv_path: Path,
    output_dir: Path,
    min_votes_tier: str = DEFAULT_MIN_VOTES_TIER,
    max_features: int = DEFAULT_MAX_FEATURES,
    svd_components: int = DEFAULT_SVD_COMPONENTS,
    top_k: int = DEFAULT_TOP_K,
    chunk_size: int = DEFAULT_CHUNK_SIZE,
    dataset_label: str = "tmdb",
    include_unvoted: bool = False,
) -> dict[str, object]:
    """Execute all 5 offline training stages and persist artifacts to ``output_dir``."""
    min_votes = MIN_VOTES_PRESETS[min_votes_tier]

    raw_df = load_dataset(csv_path)
    filtered_df = filter_movies(
        raw_df,
        min_votes=min_votes,
        include_unvoted=include_unvoted,
    )
    if len(filtered_df) < 2:
        raise ValueError(
            f"Only {len(filtered_df)} movie(s) remained after filtering (min_votes={min_votes}). "
            "Try a lower --min-votes tier."
        )

    logger.info("Stage 3: Building stemmed feature corpus for %d movies.", len(filtered_df))
    corpus = build_feature_corpus(filtered_df)

    logger.info("Stage 4: Vectorising and reducing dimensionality.")
    vectors, vectorizer, svd = vectorise_and_reduce(
        corpus,
        max_features=max_features,
        svd_components=svd_components,
    )

    logger.info("Stage 5: Computing chunked top-%d neighbours.", top_k)
    neighbors_idx, neighbors_scores = compute_topk_neighbours(
        vectors,
        top_k=top_k,
        chunk_size=chunk_size,
    )

    metadata = build_metadata_frame(filtered_df)
    config: dict[str, object] = {
        "movie_count": int(len(metadata)),
        "top_k": int(neighbors_idx.shape[1]),
        "svd_components": int(vectors.shape[1]),
        "min_votes_tier": min_votes_tier,
        "min_votes": int(min_votes),
        "max_features": int(max_features),
        "chunk_size": int(chunk_size),
        "dataset_label": dataset_label,
        "built_at": datetime.now(UTC).isoformat(),
    }

    save_artifacts(
        output_dir=output_dir,
        metadata=metadata,
        neighbors_idx=neighbors_idx,
        neighbors_scores=neighbors_scores,
        vectorizer=vectorizer,
        svd=svd,
        config=config,
    )
    return config


def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    """Parse command-line arguments for offline training."""
    parser = argparse.ArgumentParser(
        description="Train the Content-Based Movie Recommendation System model."
    )
    parser.add_argument(
        "--csv",
        type=Path,
        required=True,
        help="Path to the input TMDB-shaped CSV file.",
    )
    parser.add_argument(
        "--output",
        type=Path,
        default=DEFAULT_OUTPUT_DIR,
        help=f"Directory to write model artifacts (default: {DEFAULT_OUTPUT_DIR}).",
    )
    parser.add_argument(
        "--min-votes",
        choices=tuple(MIN_VOTES_PRESETS.keys()),
        default=DEFAULT_MIN_VOTES_TIER,
        help="Minimum vote count preset: low=5, medium=50, high=500 (default: high).",
    )
    parser.add_argument(
        "--max-features",
        type=int,
        default=DEFAULT_MAX_FEATURES,
        help=f"Maximum TF-IDF vocabulary size, typically 10000-20000 (default: {DEFAULT_MAX_FEATURES}).",
    )
    parser.add_argument(
        "--svd-components",
        type=int,
        default=DEFAULT_SVD_COMPONENTS,
        help=f"Number of TruncatedSVD components (default: {DEFAULT_SVD_COMPONENTS}).",
    )
    parser.add_argument(
        "--top-k",
        type=int,
        default=DEFAULT_TOP_K,
        help=f"Number of nearest neighbours stored per movie (default: {DEFAULT_TOP_K}).",
    )
    parser.add_argument(
        "--chunk-size",
        type=int,
        default=DEFAULT_CHUNK_SIZE,
        help=f"Row chunk size for cosine similarity computation (default: {DEFAULT_CHUNK_SIZE}).",
    )
    parser.add_argument(
        "--dataset-label",
        type=str,
        default="tmdb",
        help="Short label describing the training dataset stored in config.json.",
    )
    parser.add_argument(
        "--include-unvoted",
        action="store_true",
        help="Retain curated movies that have no vote_count (vote_count == 0).",
    )
    parser.add_argument(
        "--log-level",
        type=str,
        default="INFO",
        help="Logging verbosity level (default: INFO).",
    )
    return parser.parse_args(argv)


def main(argv: list[str] | None = None) -> int:
    """CLI entrypoint for offline model training."""
    args = parse_args(argv)
    configure_logging(args.log_level)

    config = run_training_pipeline(
        csv_path=args.csv,
        output_dir=args.output,
        min_votes_tier=args.min_votes,
        max_features=args.max_features,
        svd_components=args.svd_components,
        top_k=args.top_k,
        chunk_size=args.chunk_size,
        dataset_label=args.dataset_label,
        include_unvoted=args.include_unvoted,
    )

    print(
        "Training complete | "
        f"movies={config['movie_count']} | "
        f"top_k={config['top_k']} | "
        f"svd={config['svd_components']} | "
        f"min_votes={config['min_votes_tier']} ({config['min_votes']}) | "
        f"output={args.output}"
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
