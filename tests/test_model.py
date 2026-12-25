"""Checks for src/model.py (Mini-CLIP). Uses random weights (pretrained=False): fast, tests wiring only.

Run: pytest tests/test_model.py -v   (first run downloads DistilBERT's small config + tokenizer)
"""

import math
import sys
from pathlib import Path

import pytest
import torch
import yaml

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from loss import contrastive_loss
from model import build_minclip

CFG = yaml.safe_load(open(ROOT / "configs/minclip.yaml"))["model"]


@pytest.fixture(scope="module")
def parts():
    torch.manual_seed(42)
    return build_minclip(CFG, pretrained=False)


def batch(tokenizer, n: int = 3):
    pixels = torch.randn(n, 3, 224, 224)
    tokens = tokenizer(["a red saree", "shaadi ke liye laal lehenga", "men's kurta"][:n],
                       padding=True, truncation=True, max_length=CFG["max_text_tokens"], return_tensors="pt")
    return pixels, tokens


def test_outputs_are_unit_vectors_of_embed_dim(parts):
    model, _, tokenizer = parts
    pixels, tokens = batch(tokenizer)
    img, txt, scale = model(pixels, tokens["input_ids"], tokens["attention_mask"])
    assert img.shape == txt.shape == (3, CFG["embed_dim"])
    assert torch.allclose(img.norm(dim=-1), torch.ones(3), atol=1e-5)
    assert torch.allclose(txt.norm(dim=-1), torch.ones(3), atol=1e-5)


def test_scale_starts_at_one_over_temperature_and_is_capped(parts):
    model, _, _ = parts
    assert model.scale().item() == pytest.approx(1 / 0.07, rel=1e-4)    # 14.3
    with torch.no_grad():
        model.log_scale.fill_(math.log(1000))
    assert model.scale().item() == pytest.approx(CFG["max_scale"])      # capped at 100
    with torch.no_grad():
        model.log_scale.fill_(math.log(1 / 0.07))


def test_loss_backpropagates_into_both_encoders_and_scale(parts):
    model, _, tokenizer = parts
    pixels, tokens = batch(tokenizer)
    model.zero_grad()
    contrastive_loss(*model(pixels, tokens["input_ids"], tokens["attention_mask"])).backward()
    assert model.image_proj.weight.grad is not None and model.text_proj.weight.grad is not None
    assert next(model.image_encoder.parameters()).grad is not None
    assert next(model.text_encoder.parameters()).grad is not None
    assert model.log_scale.grad is not None
