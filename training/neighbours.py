"""Chunked cosine-similarity nearest-neighbour computation.

Computes exact top-k neighbours via block matrix multiplication against an
L2-normalised feature matrix so memory stays bounded and an N x N matrix is
never materialised.
"""

from __future__ import annotations

import logging

import numpy as np

from training.columns import DEFAULT_CHUNK_SIZE, DEFAULT_TOP_K

logger = logging.getLogger(__name__)


def compute_topk_neighbours(
    vectors: np.ndarray,
    top_k: int = DEFAULT_TOP_K,
    chunk_size: int = DEFAULT_CHUNK_SIZE,
) -> tuple[np.ndarray, np.ndarray]:
    """Compute top-k cosine neighbours per row in fixed-size row chunks.

    Args:
        vectors: 2D array of shape ``(n_movies, n_features)`` with L2-normalised rows.
        top_k: Maximum number of neighbours to retain per movie (excluding self).
        chunk_size: Number of query rows processed per matrix multiplication block.

    Returns:
        Tuple of ``(neighbors_idx, neighbors_scores)`` with shapes ``(n_movies, k)``
        and dtypes ``int32`` and ``float32`` respectively, where ``k = min(top_k, n_movies - 1)``.
        Scores are sorted descending and clamped to ``[-1.0, 1.0]``.
    """
    if vectors.ndim != 2:
        raise ValueError(f"Expected a 2D vector matrix, got shape {vectors.shape}.")

    n_movies = vectors.shape[0]
    if n_movies < 2:
        raise ValueError("At least 2 movies are required to compute nearest neighbours.")
    if top_k < 1:
        raise ValueError("top_k must be at least 1.")
    if chunk_size < 1:
        raise ValueError("chunk_size must be at least 1.")

    effective_k = min(top_k, n_movies - 1)
    matrix = np.asarray(vectors, dtype=np.float32)

    neighbors_idx = np.empty((n_movies, effective_k), dtype=np.int32)
    neighbors_scores = np.empty((n_movies, effective_k), dtype=np.float32)

    matrix_t = matrix.T
    total_chunks = (n_movies + chunk_size - 1) // chunk_size

    for chunk_num, start in enumerate(range(0, n_movies, chunk_size), start=1):
        end = min(start + chunk_size, n_movies)
        block_size = end - start

        # Dot product of L2-normalised rows equals cosine similarity.
        similarities = matrix[start:end] @ matrix_t

        # Exclude self-matches from candidate selection.
        row_positions = np.arange(block_size)
        col_positions = np.arange(start, end)
        similarities[row_positions, col_positions] = -np.inf

        # argpartition finds the top-k indices in O(N) without sorting all N items.
        candidate_idx = np.argpartition(similarities, -effective_k, axis=1)[:, -effective_k:]
        candidate_scores = np.take_along_axis(similarities, candidate_idx, axis=1)

        # Sort only the top-k candidates in descending similarity order.
        order = np.argsort(-candidate_scores, axis=1)
        sorted_idx = np.take_along_axis(candidate_idx, order, axis=1)
        sorted_scores = np.take_along_axis(candidate_scores, order, axis=1)

        neighbors_idx[start:end] = sorted_idx.astype(np.int32, copy=False)
        neighbors_scores[start:end] = np.clip(sorted_scores, -1.0, 1.0).astype(
            np.float32, copy=False
        )

        if chunk_num == 1 or chunk_num == total_chunks or chunk_num % 10 == 0:
            logger.info(
                "Computed neighbours for chunk %d/%d (%d/%d movies).",
                chunk_num,
                total_chunks,
                end,
                n_movies,
            )

    return neighbors_idx, neighbors_scores
