"""Offline evaluation metrics and qualitative sanity checks for trained models.

Computes:
    - Genre-overlap Precision@K (K=5, 10, 15)
    - Mean Jaccard genre similarity@15
    - Intra-list diversity@15 (1 - mean pairwise Jaccard genre similarity)
    - Catalog coverage@15 (fraction of catalog films appearing in any top-15 list)

Saves metrics to ``<model_dir>/eval.json`` and prints a concise CLI summary including
qualitative top-5 neighbours for well-known benchmark titles.
"""

from __future__ import annotations

import argparse
import json
import logging
import sys
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd

PROJECT_ROOT = Path(__file__).resolve().parent.parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from training.columns import DEFAULT_OUTPUT_DIR  # noqa: E402

logger = logging.getLogger(__name__)

SANITY_CHECK_TITLES: tuple[str, ...] = (
    "Spirited Away",
    "Inception",
    "The Dark Knight",
    "The Godfather",
)


def _genre_set(genres_str: str) -> set[str]:
    if not genres_str or not str(genres_str).strip():
        return set()
    return {part.strip().lower() for part in str(genres_str).split(",") if part.strip()}


def _jaccard(a: set[str], b: set[str]) -> float:
    if not a and not b:
        return 0.0
    union = a | b
    return len(a & b) / len(union) if union else 0.0


def evaluate_model(
    model_dir: Path,
    sample_size: int = 200,
    seed: int = 42,
) -> dict[str, Any]:
    """Compute offline recommendation quality metrics on a random sample of movies."""
    config_path = model_dir / "config.json"
    metadata_path = model_dir / "movie_metadata.parquet"
    idx_path = model_dir / "neighbors_idx.npy"
    scores_path = model_dir / "neighbors_scores.npy"

    with config_path.open("r", encoding="utf-8") as fh:
        config = json.load(fh)

    metadata = pd.read_parquet(metadata_path)
    neighbors_idx = np.load(idx_path, mmap_mode="r")
    neighbors_scores = np.load(scores_path, mmap_mode="r")

    n_movies, top_k = neighbors_idx.shape
    genre_sets = [_genre_set(val) for val in metadata["genres"]]

    rng = np.random.default_rng(seed)
    eval_count = min(sample_size, n_movies)
    sample_indices = rng.choice(n_movies, size=eval_count, replace=False)

    ks = [k for k in (5, 10, 15) if k <= top_k]
    precision_totals = {k: 0.0 for k in ks}
    jaccard_totals: list[float] = []
    diversity_totals: list[float] = []
    recommended_items_at_15: set[int] = set()

    max_k = min(15, top_k)

    for row_idx in sample_indices:
        query_genres = genre_sets[int(row_idx)]
        nbrs = [int(x) for x in neighbors_idx[int(row_idx), :max_k]]
        recommended_items_at_15.update(nbrs)

        for k in ks:
            hits = sum(
                1 for nbr in nbrs[:k] if query_genres and (query_genres & genre_sets[nbr])
            )
            precision_totals[k] += hits / k

        if query_genres:
            j_scores = [_jaccard(query_genres, genre_sets[nbr]) for nbr in nbrs]
            jaccard_totals.append(float(np.mean(j_scores)))

        # Intra-list diversity: 1 - mean pairwise Jaccard among recommended items.
        if len(nbrs) >= 2:
            pairwise_sims: list[float] = []
            for i in range(len(nbrs)):
                gi = genre_sets[nbrs[i]]
                for j in range(i + 1, len(nbrs)):
                    pairwise_sims.append(_jaccard(gi, genre_sets[nbrs[j]]))
            diversity_totals.append(1.0 - float(np.mean(pairwise_sims)))

    metrics: dict[str, Any] = {
        "movie_count": int(n_movies),
        "sample_size": int(eval_count),
        "dataset_label": config.get("dataset_label", "unknown"),
        "precision_at_k": {
            str(k): round(precision_totals[k] / eval_count, 4) for k in ks
        },
        "mean_jaccard_genre_similarity": round(float(np.mean(jaccard_totals)), 4)
        if jaccard_totals
        else 0.0,
        "intra_list_diversity": round(float(np.mean(diversity_totals)), 4)
        if diversity_totals
        else 0.0,
        "catalog_coverage_at_15": round(len(recommended_items_at_15) / n_movies, 4),
    }

    # Qualitative top-5 sanity check
    title_to_idx = {str(t).lower(): idx for idx, t in enumerate(metadata["title"])}
    sanity_checks: dict[str, list[dict[str, Any]]] = {}
    for title in SANITY_CHECK_TITLES:
        idx = title_to_idx.get(title.lower())
        if idx is None:
            continue
        nbrs = neighbors_idx[idx, : min(5, top_k)]
        scrs = neighbors_scores[idx, : min(5, top_k)]
        sanity_checks[title] = [
            {
                "title": str(metadata.iloc[int(n)]["title"]),
                "year": int(metadata.iloc[int(n)]["year"]),
                "score": round(float(s), 4),
                "genres": str(metadata.iloc[int(n)]["genres"]),
            }
            for n, s in zip(nbrs, scrs, strict=True)
        ]

    metrics["sanity_checks"] = sanity_checks

    eval_path = model_dir / "eval.json"
    with eval_path.open("w", encoding="utf-8") as fh:
        json.dump(metrics, fh, indent=2)

    logger.info("Saved evaluation report to %s", eval_path)
    return metrics


def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Evaluate a trained movie recommender model directory."
    )
    parser.add_argument(
        "--model-dir",
        type=Path,
        default=DEFAULT_OUTPUT_DIR,
        help=f"Path to trained model artifacts (default: {DEFAULT_OUTPUT_DIR}).",
    )
    parser.add_argument(
        "--sample-size",
        type=int,
        default=200,
        help="Number of random movies to evaluate (default: 200).",
    )
    parser.add_argument(
        "--seed",
        type=int,
        default=42,
        help="Random seed for reproducible sampling (default: 42).",
    )
    return parser.parse_args(argv)


def main(argv: list[str] | None = None) -> int:
    logging.basicConfig(
        level=logging.INFO,
        format="%(asctime)s | %(levelname)-8s | %(name)s | %(message)s",
        datefmt="%Y-%m-%d %H:%M:%S",
    )
    args = parse_args(argv)
    metrics = evaluate_model(args.model_dir, sample_size=args.sample_size, seed=args.seed)

    print("=== Offline Evaluation Summary ===")
    print(f"Dataset: {metrics['dataset_label']} ({metrics['movie_count']} movies, n={metrics['sample_size']})")
    for k, val in metrics["precision_at_k"].items():
        print(f"Genre-overlap Precision@{k}: {val:.4f}")
    print(f"Mean Jaccard genre similarity@15: {metrics['mean_jaccard_genre_similarity']:.4f}")
    print(f"Intra-list diversity@15: {metrics['intra_list_diversity']:.4f}")
    print(f"Catalog coverage@15: {metrics['catalog_coverage_at_15']:.4f}")

    if metrics["sanity_checks"]:
        print("\n=== Qualitative Top-5 Sanity Checks ===")
        for query_title, items in metrics["sanity_checks"].items():
            print(f"\n{query_title}:")
            for rank, item in enumerate(items, start=1):
                print(
                    f"  {rank}. {item['title']} ({item['year']}) "
                    f"| score={item['score']:.4f} | genres={item['genres']}"
                )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
