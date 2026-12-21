"""Tests for the FAISS index built in embed.py.

Run: pytest tests/ -v
"""

import sys
from pathlib import Path

import numpy as np
import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from embed import build_index


def unit_vectors(n: int, d: int, seed: int = 42) -> np.ndarray:
    v = np.random.default_rng(seed).normal(size=(n, d)).astype("float32")
    return v / np.linalg.norm(v, axis=1, keepdims=True)


def test_each_vector_finds_itself_first():
    v = unit_vectors(100, 16)
    scores, idx = build_index(v).search(v, 1)
    assert (idx[:, 0] == np.arange(100)).all()
    assert np.allclose(scores[:, 0], 1.0, atol=1e-5)  # cosine of a vector with itself


def test_scores_equal_cosine_similarity():
    v = unit_vectors(50, 16)
    q = unit_vectors(3, 16, seed=7)
    scores, idx = build_index(v).search(q, 5)
    expected = q @ v.T  # cosine, because all vectors have length 1
    for row in range(3):
        assert np.allclose(scores[row], expected[row, idx[row]], atol=1e-5)
        assert (np.diff(scores[row]) <= 1e-6).all()  # results come back best-first


def test_rejects_unnormalised_vectors():
    with pytest.raises(AssertionError):
        build_index(np.ones((4, 8), dtype="float32"))
