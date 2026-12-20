"""Unit tests verifying chunked top-k cosine neighbours against brute-force computation."""

from __future__ import annotations

import numpy as np
from sklearn.preprocessing import normalize

from training.neighbours import compute_topk_neighbours


def test_chunked_topk_matches_brute_force_and_preserves_dtypes() -> None:
    rng = np.random.default_rng(123)
    raw = rng.standard_normal((75, 24)).astype(np.float32)
    vectors = normalize(raw, norm="l2").astype(np.float32)

    top_k = 12
    idx_chunked, scores_chunked = compute_topk_neighbours(vectors, top_k=top_k, chunk_size=16)

    assert idx_chunked.shape == (75, top_k)
    assert scores_chunked.shape == (75, top_k)
    assert idx_chunked.dtype == np.int32
    assert scores_chunked.dtype == np.float32

    # Brute-force reference
    sim_full = vectors @ vectors.T
    np.fill_diagonal(sim_full, -np.inf)
    idx_ref = np.argsort(-sim_full, axis=1)[:, :top_k]
    scores_ref = np.take_along_axis(sim_full, idx_ref, axis=1)

    # Scores match tightly and are sorted descending in [-1, 1]
    assert np.allclose(scores_chunked, scores_ref, atol=1e-5)
    assert np.all(scores_chunked[:, :-1] >= scores_chunked[:, 1:])
    assert np.all((scores_chunked >= -1.0) & (scores_chunked <= 1.0))

    # Self-index is never included in any row's neighbour list
    for row_i in range(vectors.shape[0]):
        assert row_i not in idx_chunked[row_i]
        # Verify neighbour scores correspond accurately to the reported indices
        recomputed = vectors[row_i] @ vectors[idx_chunked[row_i]].T
        assert np.allclose(recomputed, scores_chunked[row_i], atol=1e-5)
