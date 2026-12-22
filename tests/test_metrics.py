"""Toy-data checks for src/metrics.py (written by Jalaj). Values worked out by hand.

Run: pytest tests/test_metrics.py -v
"""

import math
import sys
from pathlib import Path

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from metrics import ndcg_at_k, precision_at_k, recall_at_k, reciprocal_rank

RETRIEVED = ["a", "b", "c", "d", "e"]   # ranked, best first
RELEVANT = {"b", "d", "x"}              # hits at rank 2 and 4; "x" was never found


def test_precision_at_k():
    assert precision_at_k(RETRIEVED, RELEVANT, 5) == pytest.approx(2 / 5)
    assert precision_at_k(RETRIEVED, RELEVANT, 1) == 0.0          # rank 1 ("a") is wrong


def test_recall_at_k():
    assert recall_at_k(RETRIEVED, RELEVANT, 5) == pytest.approx(2 / 3)
    assert recall_at_k(RETRIEVED, RELEVANT, 2) == pytest.approx(1 / 3)


def test_reciprocal_rank():
    assert reciprocal_rank(RETRIEVED, RELEVANT) == pytest.approx(1 / 2)   # first hit at rank 2
    assert reciprocal_rank(RETRIEVED, {"z"}) == 0.0                         # no hit at all


def test_ndcg_by_hand():
    dcg = 1 / math.log2(2 + 1) + 1 / math.log2(4 + 1)      # hits at ranks 2 and 4
    idcg = 1 / math.log2(2) + 1 / math.log2(3) + 1 / math.log2(4)   # 3 relevant, all at the top
    assert ndcg_at_k(RETRIEVED, RELEVANT, 5) == pytest.approx(dcg / idcg)   # ≈ 0.498


def test_ndcg_perfect_and_empty():
    assert ndcg_at_k(["b", "d", "a"], RELEVANT, 3) < 1.0          # "x" missing at rank 3
    assert ndcg_at_k(["c", "e"], RELEVANT, 2) == 0.0
    # Ideal ranking uses at most k relevant items: top 2 both right -> perfect, even though 3 are relevant
    assert ndcg_at_k(["b", "d", "a"], RELEVANT, 2) == pytest.approx(1.0)


def test_category_query_shows_why_recall_is_capped():
    relevant = {f"p{i}" for i in range(500)}                    # like a "lehenga" query
    perfect_top5 = ["p0", "p1", "p2", "p3", "p4"]
    assert precision_at_k(perfect_top5, relevant, 5) == 1.0
    assert recall_at_k(perfect_top5, relevant, 5) == pytest.approx(0.01)   # 5 / 500
