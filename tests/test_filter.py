"""Unit tests for dataset loading, malformed CSV skipping, and filtering rules."""

from __future__ import annotations

from pathlib import Path

import pandas as pd

from training.columns import MIN_VOTES_PRESETS
from training.train import filter_movies, load_dataset


def test_filter_enforces_released_min_votes_non_null_and_deduplication() -> None:
    df = pd.DataFrame(
        [
            {
                "title": "Inception",
                "overview": "Dream heist film.",
                "status": "Released",
                "release_date": "2010-07-16",
                "vote_average": 8.4,
                "vote_count": 30000,
            },
            {
                "title": "inception",  # duplicate lowercase with fewer votes -> dropped
                "overview": "Duplicate entry.",
                "status": "Released",
                "release_date": "2010-07-16",
                "vote_average": 7.0,
                "vote_count": 500,
            },
            {
                "title": "Upcoming Film",
                "overview": "Not yet released.",
                "status": "In Production",
                "release_date": "2028-01-01",
                "vote_average": 0.0,
                "vote_count": 1000,
            },
            {
                "title": "No Date Film",
                "overview": "Missing release date.",
                "status": "Released",
                "release_date": None,
                "vote_average": 7.2,
                "vote_count": 900,
            },
            {
                "title": "Missing Overview",
                "overview": "",
                "status": "Released",
                "release_date": "2020-05-01",
                "vote_average": 7.5,
                "vote_count": 900,
            },
            {
                "title": "Mid Vote Movie",
                "overview": "Passes medium tier, fails high tier.",
                "status": "Released",
                "release_date": "2019-03-12",
                "vote_average": 6.8,
                "vote_count": 120,
            },
            {
                "title": "Low Vote Movie",
                "overview": "Passes low tier only.",
                "status": "Released",
                "release_date": "2021-08-08",
                "vote_average": 6.1,
                "vote_count": 12,
            },
        ]
    )

    high = filter_movies(df, MIN_VOTES_PRESETS["high"])
    assert list(high["title"]) == ["Inception"]
    assert int(high.iloc[0]["vote_count"]) == 30000

    medium = filter_movies(df, MIN_VOTES_PRESETS["medium"])
    assert set(medium["title"]) == {"Inception", "Mid Vote Movie"}

    low = filter_movies(df, MIN_VOTES_PRESETS["low"])
    assert set(low["title"]) == {"Inception", "Mid Vote Movie", "Low Vote Movie"}


def test_load_dataset_skips_malformed_rows(tmp_path: Path) -> None:
    csv_path = tmp_path / "malformed.csv"
    csv_path.write_text(
        "title,overview,genres,vote_average,vote_count,release_date,status\n"
        "Good Movie,A valid plot overview.,Drama,7.5,1000,2020-01-01,Released\n"
        "Bad,Row,With,Too,Many,Extra,Columns,Here,Oops\n"
        "Second Movie,Another valid plot.,Action,8.0,2000,2021-02-02,Released\n",
        encoding="utf-8",
    )

    loaded = load_dataset(csv_path)
    assert list(loaded["title"]) == ["Good Movie", "Second Movie"]
