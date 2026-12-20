"""Shared pytest fixtures."""

from __future__ import annotations

from pathlib import Path

import pytest

from recommender.engine import MovieRecommender, reset_recommender

PROJECT_ROOT = Path(__file__).resolve().parent.parent
DEMO_MODEL_DIR = PROJECT_ROOT / "demo_model"


@pytest.fixture(scope="session")
def demo_model_dir() -> Path:
    assert DEMO_MODEL_DIR.is_dir(), "demo_model/ must exist before running tests."
    return DEMO_MODEL_DIR


@pytest.fixture
def ready_recommender(demo_model_dir: Path) -> MovieRecommender:
    rec = reset_recommender(demo_model_dir)
    rec.load()
    return rec


@pytest.fixture
def loading_recommender(demo_model_dir: Path) -> MovieRecommender:
    return reset_recommender(demo_model_dir)
