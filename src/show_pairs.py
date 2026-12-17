"""Save one picture per similarity band, showing train/test pairs side by side.

Why: to pick the dedupe threshold by looking, not guessing. In each band you check:
are these the SAME photo (leak) or just similar-looking products (fine to keep)?
The right threshold is the lowest band where pairs are really copies.

Run: python src/show_pairs.py --config configs/data.yaml   (after src/dedupe.py)
Output: data/pairs/band_0.95-0.96.png, ...
"""

import argparse
from pathlib import Path

import pandas as pd
import yaml
from PIL import Image, ImageDraw

BANDS = [(0.95, 0.96), (0.96, 0.97), (0.97, 0.98), (0.98, 0.99), (0.99, 1.01)]


def contact_sheet(pairs: pd.DataFrame, image_dir: Path, w: int = 150, h: int = 200) -> Image.Image:
    """Grid of (train | test) pairs, 4 pairs per row, similarity written above each pair."""
    cols, rows = 4, (len(pairs) + 3) // 4
    sheet = Image.new("RGB", (cols * (2 * w + 10), rows * (h + 20)), "white")
    draw = ImageDraw.Draw(sheet)
    for k, row in enumerate(pairs.itertuples()):
        x, y = (k % cols) * (2 * w + 10), (k // cols) * (h + 20)
        for j, image_id in enumerate([row.train_id, row.test_id]):
            img = Image.open(image_dir / f"{image_id}.jpg")
            img.thumbnail((w, h))
            sheet.paste(img, (x + j * w, y + 18))
        draw.text((x, y + 2), f"{row.similarity:.4f}", fill="black")
    return sheet


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--config", default="configs/data.yaml")
    parser.add_argument("--per-band", type=int, default=12, help="pairs shown per band")
    args = parser.parse_args()
    cfg = yaml.safe_load(open(args.config))

    matches = pd.read_csv(cfg["dedupe"]["matches_csv"])
    out_dir = Path("data/pairs")
    out_dir.mkdir(parents=True, exist_ok=True)

    for lo, hi in BANDS:
        band = matches[(matches["similarity"] > lo) & (matches["similarity"] <= hi)]
        print(f"{lo:.2f}-{min(hi, 1):.2f}: {len(band)} train images")
        if len(band):
            sample = band.sample(min(args.per_band, len(band)), random_state=42)
            contact_sheet(sample, Path(cfg["resize"]["out_dir"])).save(out_dir / f"band_{lo:.2f}-{min(hi, 1):.2f}.png")


if __name__ == "__main__":
    main()
