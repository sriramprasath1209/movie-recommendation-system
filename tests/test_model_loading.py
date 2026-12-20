"""Tests for error handling when MODEL_DIR is missing, incomplete, or corrupt."""

from __future__ import annotations

import json
import shutil
from pathlib import Path

import numpy as np
import pytest

from recommender.engine import MovieRecommender
from recommender.exceptions import ModelLoadError


def test_missing_model_dir_raises_clear_error(tmp_path: Path) -> None:
    missing_dir = tmp_path / "does_not_exist"
    rec = MovieRecommender(missing_dir)

    with pytest.raises(ModelLoadError) as exc_info:
        rec.load()

    msg = str(exc_info.value)
    assert str(missing_dir) in msg
    assert "train.py" in msg
    assert rec.get_status()["status"] == "error"


def test_incomplete_model_dir_lists_missing_files(tmp_path: Path) -> None:
    partial_dir = tmp_path / "partial_model"
    partial_dir.mkdir()
    (partial_dir / "config.json").write_text("{}", encoding="utf-8")

    rec = MovieRecommender(partial_dir)
    with pytest.raises(ModelLoadError) as exc_info:
        rec.load()

    msg = str(exc_info.value)
    assert "neighbors_idx.npy" in msg
    assert "movie_metadata.parquet" in msg
    assert "train.py" in msg


def test_corrupt_shape_mismatch_raises_clear_error(tmp_path: Path, demo_model_dir: Path) -> None:
    corrupt_dir = tmp_path / "corrupt_model"
    shutil.copytree(demo_model_dir, corrupt_dir, ignore=shutil.ignore_patterns("*.pkl"))

    # Replace neighbors_idx.npy with an incompatible shape.
    bad_idx = np.zeros((5, 5), dtype=np.int32)
    np.save(corrupt_dir / "neighbors_idx.npy", bad_idx)

    rec = MovieRecommender(corrupt_dir)
    with pytest.raises(ModelLoadError) as exc_info:
        rec.load()

    assert "does not match expected" in str(exc_info.value)


def test_corrupt_config_json_raises_clear_error(tmp_path: Path, demo_model_dir: Path) -> None:
    corrupt_dir = tmp_path / "bad_json"
    shutil.copytree(demo_model_dir, corrupt_dir, ignore=shutil.ignore_patterns("*.pkl"))
    (corrupt_dir / "config.json").write_text(json.dumps({"movie_count": "invalid"}), encoding="utf-8")

    rec = MovieRecommender(corrupt_dir)
    with pytest.raises(ModelLoadError) as exc_info:
        rec.load()

    assert "config.json" in str(exc_info.value)
