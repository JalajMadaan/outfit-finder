"""Resize every product image so its short side is 224 px, saved as data/images_224/{id}.jpg.

Why: raw images vary (85-720 px wide). CLIP works at 224 px, so resizing once up front
makes every later step (dedupe, training, embedding) read smaller files and run faster.
We keep the aspect ratio and do not crop, so training can still apply random crops.

Run:   python src/resize_images.py --config configs/data.yaml
Kaggle: add --dataset-root /kaggle/input/...   Quick test: add --limit 100
"""

import argparse
from pathlib import Path

import pandas as pd
import yaml
from PIL import Image


def resize_short_side(img: Image.Image, short_side: int) -> Image.Image:
    """Scale so the shorter side equals `short_side`, keeping the aspect ratio."""
    w, h = img.size
    scale = short_side / min(w, h)
    return img.resize((round(w * scale), round(h * scale)), Image.Resampling.BICUBIC)


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--config", default="configs/data.yaml")
    parser.add_argument("--dataset-root", help="overrides dataset_root in the config (e.g. on Kaggle)")
    parser.add_argument("--limit", type=int, help="only the first N products per split (quick test)")
    parser.add_argument("--split", help="only this split, e.g. test (to embed the catalogue locally)")
    args = parser.parse_args()
    cfg = yaml.safe_load(open(args.config))

    root = Path(args.dataset_root or cfg["dataset_root"]).expanduser()
    r = cfg["resize"]
    out_dir = Path(r["out_dir"])
    out_dir.mkdir(parents=True, exist_ok=True)

    products = pd.read_csv(cfg["products"]["out_csv"])
    if args.split:
        products = products[products["split"] == args.split]
    if args.limit:
        products = products.groupby("split").head(args.limit)

    done = skipped = 0
    for i, row in enumerate(products.itertuples(), start=1):
        dst = out_dir / f"{row.id}.jpg"
        if dst.exists():  # lets a stopped run resume where it left off
            skipped += 1
            continue
        img = Image.open(root / row.path).convert("RGB")  # some images are PNG/CMYK; CLIP needs RGB
        resize_short_side(img, r["short_side"]).save(dst, quality=r["jpeg_quality"])
        done += 1
        if i % 5000 == 0:
            print(f"{i}/{len(products)}")

    print(f"resized {done}, already done {skipped}, total {len(products)} -> {out_dir}")


if __name__ == "__main__":
    main()
