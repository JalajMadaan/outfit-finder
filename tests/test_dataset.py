"""Checks for src/dataset.py on a tiny fake dataset (3 images written to a temp folder).

Run: pytest tests/test_dataset.py -v
"""

import sys
from pathlib import Path

import pandas as pd
import pytest
import torch
from PIL import Image

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from dataset import CaptionPairs, TokenizeBatch, load_captions

CAPTIONS = pd.DataFrame({
    "id":      ["train_1", "train_1", "train_1", "train_2", "train_3", "val_1", "val_1"],
    "split":   ["train"] * 5 + ["val"] * 2,
    "caption": ["a saree", "a red saree", "laal saree", "a kurta", "a leaked photo",
                "a lehenga", "shaadi ke liye lehenga"],
    "source":  ["template"] * 6 + ["title"],
})


@pytest.fixture
def root(tmp_path: Path) -> Path:
    (tmp_path / "images").mkdir()
    for pid in ["train_1", "train_3", "val_1"]:          # train_2 has no image on purpose
        Image.new("RGB", (32, 32)).save(tmp_path / "images" / f"{pid}.jpg")
    CAPTIONS.to_csv(tmp_path / "captions.csv", index=False)
    pd.DataFrame({"train_id": ["train_3"], "test_id": ["test_9"], "similarity": [0.99]}).to_csv(
        tmp_path / "leaks.csv", index=False)
    return tmp_path


CFG = {"captions_csv": "captions.csv", "leaks_csv": "leaks.csv", "image_dir": "images"}


def test_leaked_photos_are_dropped(root):
    caps = load_captions(CFG, "train", root, smoke=True)
    assert "train_3" not in set(caps["id"])


def test_missing_images_stop_a_real_run_but_are_skipped_in_smoke_mode(root):
    with pytest.raises(FileNotFoundError):
        load_captions(CFG, "train", root, smoke=False)       # train_2 has no image
    assert set(load_captions(CFG, "train", root, smoke=True)["id"]) == {"train_1"}


def test_refuses_to_run_if_a_test_photo_is_in_the_captions(root):
    bad = pd.concat([CAPTIONS, pd.DataFrame([{"id": "test_5", "split": "train",
                                              "caption": "x", "source": "template"}])])
    bad.to_csv(root / "captions.csv", index=False)
    with pytest.raises(AssertionError):
        load_captions(CFG, "train", root, smoke=True)


def test_val_caption_is_fixed_and_train_caption_varies(root):
    to_tensor = lambda img: torch.zeros(3, 4, 4)
    val = CaptionPairs(load_captions(CFG, "val", root, smoke=True), root / "images", to_tensor, fixed_caption=True)
    assert {val[0][1] for _ in range(20)} == {"shaadi ke liye lehenga"}   # the title is preferred
    train = CaptionPairs(load_captions(CFG, "train", root, smoke=True), root / "images", to_tensor, fixed_caption=False)
    assert {train[0][1] for _ in range(50)} == {"a saree", "a red saree", "laal saree"}


def test_collate_stacks_images_and_pads_captions_to_longest():
    from transformers import AutoTokenizer
    collate = TokenizeBatch(AutoTokenizer.from_pretrained("distilbert-base-uncased"), max_tokens=32)
    pixels, ids, mask = collate([(torch.zeros(3, 224, 224), "a saree"),
                                 (torch.zeros(3, 224, 224), "shaadi ke liye laal lehenga")])
    assert pixels.shape == (2, 3, 224, 224)
    assert ids.shape == mask.shape and ids.shape[0] == 2
    assert mask[0].sum() < mask[1].sum()     # the short caption is padded, the mask marks padding
