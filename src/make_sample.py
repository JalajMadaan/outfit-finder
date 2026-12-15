"""Copy a small, class-balanced sample of IndoFashion images into the project.

Why: we test code locally on ~50 images before spending Kaggle GPU hours,
and we use the same dataset everywhere (D-14). Sampling is from val, never test.

Run: python src/make_sample.py --config configs/data.yaml
"""

import argparse
import json
import random
import shutil
from pathlib import Path

import pandas as pd
import yaml


def load_rows(dataset_root: Path, split: str) -> list[dict]:
    """Read one {split}_data.json file (JSON Lines: one product per line)."""
    with open(dataset_root / f"{split}_data.json") as f:
        return [json.loads(line) for line in f]


def pick_balanced(rows: list[dict], size: int, seed: int) -> list[dict]:
    """Pick `size` rows spread evenly over classes.

    50 images / 15 classes = 3 each, and the 5 left over go one each to the first 5 classes.
    """
    rng = random.Random(seed)
    by_class: dict[str, list[dict]] = {}
    for row in rows:
        by_class.setdefault(row["class_label"], []).append(row)

    classes = sorted(by_class)
    per_class, extra = divmod(size, len(classes))
    picked = []
    for i, label in enumerate(classes):
        n = per_class + (1 if i < extra else 0)
        picked += rng.sample(by_class[label], n)
    return picked


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--config", default="configs/data.yaml")
    cfg = yaml.safe_load(open(parser.parse_args().config))

    dataset_root = Path(cfg["dataset_root"]).expanduser()
    s = cfg["sample"]
    out_dir = Path(s["out_dir"])
    (out_dir / "images").mkdir(parents=True, exist_ok=True)

    picked = pick_balanced(load_rows(dataset_root, s["split"]), s["size"], s["seed"])

    records = []
    for row in picked:
        src = dataset_root / row["image_path"]  # e.g. images/val/123.jpeg
        image_id = f"{s['split']}_{src.stem}"   # e.g. val_123, unique across splits
        dst = out_dir / "images" / f"{image_id}.jpeg"
        shutil.copy(src, dst)
        records.append({
            "id": image_id,
            "path": str(dst),
            "class": row["class_label"],
            "title": row["product_title"],
        })

    df = pd.DataFrame(records)
    df.to_csv(out_dir / "sample.csv", index=False)
    print(f"copied {len(df)} images to {out_dir / 'images'}")
    print(df["class"].value_counts().sort_index().to_string())


if __name__ == "__main__":
    main()
