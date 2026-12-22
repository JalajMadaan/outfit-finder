"""Tests for search_service.Searcher, using a fake encoder (no CLIP download needed).

Run: pytest tests/ -v
"""

import sys
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from embed import build_index
from search_service import Searcher

# 3 products on 3 axes, so we know exactly which one each query should find
VECTORS = np.eye(3, dtype="float32")
IDS = ["p0", "p1", "p2"]
PRODUCTS = pd.DataFrame({"id": IDS, "class": ["saree", "lehenga", "sherwani"],
                         "title": ["red saree", "pink lehenga", "cream sherwani"],
                         "image_url": ["https://x/0.jpg", None, "https://x/2.jpg"]})
FAKE_TEXT = {"saree": [1, 0, 0], "lehenga": [0, 1, 0], "mostly sherwani": [0.2, 0.1, 3.0]}


def make_searcher() -> Searcher:
    encode = lambda texts: np.array([FAKE_TEXT[t] for t in texts], dtype="float32")
    return Searcher(build_index(VECTORS), IDS, encode, encode, PRODUCTS)


def test_finds_the_matching_product_first():
    s = make_searcher()
    top = s.search_vectors(s.encode_text(["lehenga"]), k=3)[0]
    assert top[0]["id"] == "p1" and len(top) == 3
    assert top[0]["class"] == "lehenga" and top[0]["title"] == "pink lehenga"
    assert top[0]["image_url"] == ""   # a missing link comes back as "", not NaN


def test_query_is_normalised_so_scores_are_cosine():
    s = make_searcher()
    top = s.search_vectors(s.encode_text(["mostly sherwani"]), k=1)[0][0]
    assert top["id"] == "p2"
    assert top["score"] <= 1.0 + 1e-6  # an unnormalised query would score 3.0


def test_batch_returns_one_list_per_query_best_first():
    s = make_searcher()
    results = s.search_vectors(s.encode_text(["saree", "lehenga"]), k=2)
    assert len(results) == 2 and all(len(r) == 2 for r in results)
    assert [results[0][0]["id"], results[1][0]["id"]] == ["p0", "p1"]
    assert results[0][0]["score"] >= results[0][1]["score"]
