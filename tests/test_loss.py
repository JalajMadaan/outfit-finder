"""Checks for src/loss.py (written by Jalaj). Each test is one fact about contrastive loss.

Run: pytest tests/test_loss.py -v
"""

import math
import sys
from pathlib import Path

import pytest
import torch
import torch.nn.functional as F

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from loss import contrastive_loss


def unit(x: torch.Tensor) -> torch.Tensor:
    return F.normalize(x, dim=-1)


def test_untrained_model_gives_log_batch_size():
    # every photo looks the same as every caption -> each right answer has probability 1/B
    for batch in (4, 128):
        same = unit(torch.ones(batch, 8))
        loss = contrastive_loss(same, same, logit_scale=14.3)
        assert loss.item() == pytest.approx(math.log(batch), abs=1e-4)


def test_perfect_matches_give_almost_zero():
    # photo i points exactly at caption i and away from the others; big scale = confident
    eye = torch.eye(4)
    assert contrastive_loss(eye, eye, logit_scale=100.0).item() < 1e-3


def test_wrong_pairs_cost_more_than_guessing():
    # photo i matches caption i+1, not caption i -> worse than random guessing
    eye = torch.eye(4)
    shifted = torch.roll(eye, shifts=1, dims=0)
    assert contrastive_loss(eye, shifted, logit_scale=14.3).item() > math.log(4)


def test_symmetric_swapping_photos_and_captions_gives_same_loss():
    torch.manual_seed(42)
    img, txt = unit(torch.randn(6, 16)), unit(torch.randn(6, 16))
    a = contrastive_loss(img, txt, logit_scale=14.3)
    b = contrastive_loss(txt, img, logit_scale=14.3)
    assert a.item() == pytest.approx(b.item(), abs=1e-6)


def test_returns_one_number_and_gradients_flow():
    torch.manual_seed(42)
    img = unit(torch.randn(5, 16)).requires_grad_()
    txt = unit(torch.randn(5, 16)).requires_grad_()
    scale = torch.tensor(14.3, requires_grad=True)   # learnable temperature gets a gradient too
    loss = contrastive_loss(img, txt, scale)
    assert loss.dim() == 0
    loss.backward()
    assert img.grad is not None and txt.grad is not None and scale.grad is not None
