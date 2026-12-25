"""Photo-caption pairs for contrastive training (Mini-CLIP now, fine-tuned CLIP in Week 5).

Each training photo has 4-5 captions (template, title, Qwen attributes, Hinglish).
  - train: every time a photo is loaded, pick ONE caption at random, so each epoch
    sees different wording for the same photo (cheap data augmentation).
  - val:   one FIXED caption per photo, so the validation score is comparable
    between epochs. It is the product's title when there is one: a template like
    "a lehenga" fits ~200 val photos equally, so "find your own photo" would be luck.

Data rule 1 (no leakage) is enforced here too: leaked train photos are dropped and
the code refuses to run if any test photo shows up.
"""

import random
from pathlib import Path

import pandas as pd
import torch
from PIL import Image
from torch.utils.data import Dataset


class CaptionPairs(Dataset):
    """Returns (preprocessed image, caption text) for one photo."""

    def __init__(self, captions: pd.DataFrame, image_dir: Path, preprocess,
                 fixed_caption: bool, seed: int = 42):
        self.by_id = captions.groupby("id")["caption"].apply(list).to_dict()
        self.ids = sorted(self.by_id)
        self.image_dir = Path(image_dir)
        self.preprocess = preprocess
        self.fixed_caption = fixed_caption
        titles = captions[captions["source"] == "title"].groupby("id")["caption"].first().to_dict()
        rng = random.Random(seed)
        # val: the title (specific to this product) if it has one, else a random caption
        self.fixed = {i: titles.get(i) or rng.choice(caps) for i, caps in self.by_id.items()}

    def __len__(self) -> int:
        return len(self.ids)

    def __getitem__(self, i: int) -> tuple[torch.Tensor, str]:
        pid = self.ids[i]
        image = self.preprocess(Image.open(self.image_dir / f"{pid}.jpg").convert("RGB"))
        caption = self.fixed[pid] if self.fixed_caption else random.choice(self.by_id[pid])
        return image, caption


class TokenizeBatch:
    """Collate function: stack the images and tokenise the captions of one batch together.

    Tokenising per batch (not per item) pads every caption only to the longest one
    in that batch, which keeps batches small.
    """

    def __init__(self, tokenizer, max_tokens: int):
        self.tokenizer = tokenizer
        self.max_tokens = max_tokens

    def __call__(self, items: list[tuple[torch.Tensor, str]]):
        images, captions = zip(*items)
        tokens = self.tokenizer(list(captions), padding=True, truncation=True,
                                max_length=self.max_tokens, return_tensors="pt")
        return torch.stack(images), tokens["input_ids"], tokens["attention_mask"]


def load_captions(data_cfg: dict, split: str, root: Path, smoke: bool = False) -> pd.DataFrame:
    """Captions for one split, with leaked photos removed.

    smoke=True (laptop): keep only photos whose image file exists locally.
    Otherwise every photo must have its image, or we stop: silently training on
    fewer photos than planned is a bug we want to see.
    """
    caps = pd.read_csv(root / data_cfg["captions_csv"])
    assert not caps["id"].str.startswith("test_").any(), "test photos must never be in training data"
    caps = caps[caps["split"] == split]
    leaks = set(pd.read_csv(root / data_cfg["leaks_csv"])["train_id"])
    caps = caps[~caps["id"].isin(leaks)]

    image_dir = root / data_cfg["image_dir"]
    found = {i: (image_dir / f"{i}.jpg").exists() for i in caps["id"].unique()}   # once per photo
    has_image = caps["id"].map(found)
    if smoke:
        caps = caps[has_image]
    elif not has_image.all():
        raise FileNotFoundError(f"{(~has_image).sum()} caption rows have no image in {image_dir}")
    return caps
