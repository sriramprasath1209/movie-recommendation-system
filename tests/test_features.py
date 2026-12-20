"""Unit tests for feature extraction, parsing, entity normalisation, and stemming."""

from __future__ import annotations

import pandas as pd

from training.features import (
    build_feature_text,
    clean_and_stem_text,
    normalize_entity_name,
    parse_list_field,
    stem_token,
)


def test_parse_list_field_supports_json_literal_csv_and_nulls() -> None:
    assert parse_list_field('[{"id": 28, "name": "Action"}, {"name": "Thriller"}]') == [
        "Action",
        "Thriller",
    ]
    assert parse_list_field("[{'name': 'Drama'}, {'name': 'Crime'}]") == ["Drama", "Crime"]
    assert parse_list_field("Action|Crime|Drama") == ["Action", "Crime", "Drama"]
    assert parse_list_field("Animation, Family, Fantasy") == ["Animation", "Family", "Fantasy"]
    assert parse_list_field(None) == []
    assert parse_list_field(float("nan")) == []
    assert parse_list_field("") == []
    assert parse_list_field("[]") == []


def test_normalize_entity_name_collapses_multiword_names() -> None:
    assert normalize_entity_name("Warner Bros.") == "warnerbros"
    assert normalize_entity_name("Studio Ghibli") == "studioghibli"
    assert normalize_entity_name("United States of America") == "unitedstatesofamerica"
    assert normalize_entity_name("") == ""


def test_stemming_and_text_cleaning() -> None:
    assert stem_token("running") == stem_token("runs")
    cleaned = clean_and_stem_text("Dreaming, Thieves & Subconscious Worlds!")
    assert "dream" in cleaned
    assert "," not in cleaned
    assert "!" not in cleaned
    assert "&" not in cleaned


def test_build_feature_text_repeats_genres_twice_and_handles_nulls() -> None:
    row = pd.Series(
        {
            "genres": '[{"name": "Science Fiction"}, {"name": "Thriller"}]',
            "keywords": "dream, heist",
            "studios": '[{"name": "Warner Bros."}]',
            "countries": '[{"name": "United States of America"}]',
            "director": "Christopher Nolan",
            "cast": "Leonardo DiCaprio|Joseph Gordon-Levitt",
            "overview": "A thief steals corporate secrets.",
            "tagline": None,
        }
    )
    doc = build_feature_text(row)
    tokens = doc.split()

    assert tokens.count("thriller") == 2
    assert tokens.count("scienc") == 2
    assert tokens.count("fiction") == 2
    assert "warnerbros" in tokens
    assert "unitedstatesofamerica" in tokens
    assert "christophernolan" in tokens
    assert "leonardodicaprio" in tokens
    assert "steal" in tokens
