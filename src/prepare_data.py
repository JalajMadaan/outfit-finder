"""Build data/products.csv: one table with every product we use.

Why one table: training, embedding and evaluation all read this file,
so there is a single source of truth for ids, splits and labels.

- train: balanced subset, `train_per_class` images per class (raw train is imbalanced)
- val, test: kept whole (already 500 per class)

Run: python src/prepare_data.py --config configs/data.yaml
"""

import argparse
import html
import json
import random
import re
from pathlib import Path

import pandas as pd
import yaml

# Placeholder titles in IndoFashion that mean "no title" (6,445 "N/A" across all splits).
MISSING_TITLES = {"n/a", "see designs"}

# Words left over after numbers are removed ("Pack of 2" -> "pack of"). Matched as whole phrases.
FILLER = re.compile(r"\b(free size|size|pack of|set of|pairs?|each)\b")


def clean_title(title: str | float, brand: str | float = "") -> str:
    """Turn a raw product title into a caption-friendly phrase (data rule 3).

    Why: titles carry useful words (colour, fabric, garment) but also noise
    (brand names, sizes, product codes) that would teach the model nothing useful.
    Rule-based on purpose: simple, fast, and every rule is easy to explain.
    """
    if not isinstance(title, str) or title.strip().lower() in MISSING_TITLES:  # NaN or "N/A"
        return ""
    text = html.unescape(title).lower()  # "&amp;" -> "&"

    if isinstance(brand, str) and len(brand) > 2 and brand.lower() != "generic":
        # \b = word boundary, so brand "rene" is not cut out of "serene"
        text = re.sub(rf"\b{re.escape(brand.lower())}\b", " ", text)

    text = text.replace("&", " and ")
    # Punctuation -> space FIRST, so glued text like "kurti(vck1293_blue" splits into separate words.
    text = re.sub(r"[^a-z0-9' ]", " ", text)
    text = " ".join(w for w in text.split() if not any(ch.isdigit() for ch in w))  # codes, sizes, counts
    text = FILLER.sub(" ", text)
    return " ".join(text.split())  # collapse repeated spaces


def load_split(dataset_root: Path, split: str) -> pd.DataFrame:
    """Read {split}_data.json (JSON Lines) into a table with our column names."""
    with open(dataset_root / f"{split}_data.json") as f:
        rows = [json.loads(line) for line in f]
    df = pd.DataFrame(rows)
    return pd.DataFrame({
        # id like "train_123": unique across splits, and the split is visible in the id
        "id": split + "_" + df["image_path"].map(lambda p: Path(p).stem),
        # path relative to dataset_root, so the same csv works on the Mac and on Kaggle
        "path": df["image_path"],
        "split": split,
        "class": df["class_label"],
        "title": df["product_title"],
        "brand": df["brand"],
    })


def balance(df: pd.DataFrame, per_class: int, seed: int) -> pd.DataFrame:
    """Randomly keep `per_class` rows of each class (fixed seed -> same rows every run)."""
    rng = random.Random(seed)
    keep = []
    for label in sorted(df["class"].unique()):
        idx = df.index[df["class"] == label].tolist()
        keep += rng.sample(idx, per_class)
    return df.loc[sorted(keep)]


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--config", default="configs/data.yaml")
    parser.add_argument("--dataset-root", help="overrides dataset_root in the config (e.g. on Kaggle)")
    args = parser.parse_args()
    cfg = yaml.safe_load(open(args.config))

    root = Path(args.dataset_root or cfg["dataset_root"]).expanduser()
    p = cfg["products"]

    train = balance(load_split(root, "train"), p["train_per_class"], p["seed"])
    products = pd.concat([train, load_split(root, "val"), load_split(root, "test")], ignore_index=True)
    products["title_clean"] = [clean_title(t, b) for t, b in zip(products["title"], products["brand"])]

    out = Path(p["out_csv"])
    out.parent.mkdir(parents=True, exist_ok=True)
    products.to_csv(out, index=False)

    print(f"wrote {len(products)} rows to {out}")
    print(products.groupby(["split", "class"]).size().unstack(0).to_string())


if __name__ == "__main__":
    main()
