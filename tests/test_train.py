"""Checks for the learning-rate schedule in src/train.py.

Run: pytest tests/test_train.py -v
"""

import sys
from pathlib import Path

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from train import warmup_cosine


def test_warmup_then_cosine_down_to_zero():
    f = warmup_cosine(total_steps=100, warmup_frac=0.1)    # 10 warmup steps
    assert f(0) == 0.0                                     # starts at 0
    assert f(5) == pytest.approx(0.5)                      # halfway up the ramp
    assert f(10) == pytest.approx(1.0)                     # full learning rate after warmup
    assert f(55) == pytest.approx(0.5)                     # halfway down the cosine
    assert f(100) == pytest.approx(0.0, abs=1e-9)          # ends at 0
