"""Unit tests for MovieRecommender, TitleMatcher, link builders, and mmap behaviour."""

from __future__ import annotations

import numpy as np
import pytest

from recommender.engine import MovieRecommender
from recommender.exceptions import InvalidQueryError, MovieNotFoundError
from recommender.links import (
    PLACEHOLDER_POSTER_STATIC_PATH,
    build_google_search_url,
    build_imdb_url,
    build_poster_url,
)


def test_exact_match_returns_15_recommendations_case_insensitively(
    ready_recommender: MovieRecommender,
) -> None:
    result = ready_recommender.recommend("spirited away")
    assert result["matched_title"] == "Spirited Away"
    assert result["match_type"] == "exact"
    assert result["did_you_mean"] == []
    assert result["count"] == 15
    assert len(result["recommendations"]) == 15
    assert all(item["title"] != "Spirited Away" for item in result["recommendations"])
    assert result["recommendations"][0]["rank"] == 1
    assert result["recommendations"][0]["imdb_url"].startswith("https://www.imdb.com/")
    assert result["recommendations"][0]["google_url"].startswith("https://www.google.com/search?q=")


def test_matching_tiers_prefix_substring_and_fuzzy(ready_recommender: MovieRecommender) -> None:
    prefix_res = ready_recommender.recommend("spirit")
    assert prefix_res["match_type"] == "prefix"
    assert prefix_res["matched_title"] == "Spirited Away"

    substring_res = ready_recommender.recommend("totoro")
    assert substring_res["match_type"] == "substring"
    assert substring_res["matched_title"] == "My Neighbor Totoro"

    fuzzy_res = ready_recommender.recommend("incepshun")
    assert fuzzy_res["match_type"] == "fuzzy"
    assert fuzzy_res["matched_title"] == "Inception"


def test_unrelated_query_does_not_false_match_in_search_or_resolve(
    ready_recommender: MovieRecommender,
) -> None:
    assert ready_recommender.search_titles("patasu") == []
    with pytest.raises(MovieNotFoundError):
        ready_recommender.recommend("patasu")


def test_not_found_and_invalid_query_raise_expected_exceptions(
    ready_recommender: MovieRecommender,
) -> None:
    with pytest.raises(InvalidQueryError):
        ready_recommender.recommend(" ")

    with pytest.raises(InvalidQueryError):
        ready_recommender.recommend("a")

    with pytest.raises(MovieNotFoundError) as exc_info:
        ready_recommender.recommend("zzzzqqqqxxxxnonexistent")
    assert exc_info.value.query == "zzzzqqqqxxxxnonexistent"


def test_mmap_arrays_are_read_only(ready_recommender: MovieRecommender) -> None:
    assert ready_recommender._neighbors_idx is not None
    assert ready_recommender._neighbors_scores is not None
    assert isinstance(ready_recommender._neighbors_idx, np.memmap)
    assert isinstance(ready_recommender._neighbors_scores, np.memmap)
    assert ready_recommender._neighbors_idx.flags.writeable is False
    assert ready_recommender._neighbors_scores.flags.writeable is False


def test_link_builders() -> None:
    assert build_poster_url("") == PLACEHOLDER_POSTER_STATIC_PATH
    assert build_poster_url(None) == PLACEHOLDER_POSTER_STATIC_PATH
    assert build_poster_url("/abc.jpg") == "https://image.tmdb.org/t/p/w500/abc.jpg"
    assert build_google_search_url("Inception", 2010) == (
        "https://www.google.com/search?q=Inception+2010+movie"
    )
    assert build_imdb_url("Inception", imdb_id="tt1375666", year=2010) == (
        "https://www.imdb.com/title/tt1375666/"
    )
    assert "imdb.com/find/?q=Unknown+Film+2022" in build_imdb_url("Unknown Film", "", 2022)
