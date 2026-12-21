"""Find train images that are near-copies of test images (data rule 1: no leakage).

Why: if a test product's photo (or a re-cropped copy) is in training, the model can
memorise it and the test score becomes too optimistic. We only compare train vs test:
duplicates inside train don't inflate the test score.

How: CLIP (model A) turns each image into a 512-d vector, L2-normalised so that
dot product = cosine similarity. For each train image we find its most similar
test image; above the threshold it is a leak and gets dropped from training.
The threshold is calibrated by looking at pairs (src/show_pairs.py), not guessed: catalogue
photos from one seller share model, pose and background, so different products can score 0.97.

Side benefit: the test vectors are saved, and reused for the model A FAISS index (Week 3).

Run: python src/dedupe.py --config configs/data.yaml   (needs resized images; GPU on Kaggle)
Quick test: add --limit 100
"""

import argparse
import json
from pathlib import Path

import numpy as np
import pandas as pd
import yaml

from embed import embed_images, load_clip, pick_device  # shared helpers (one copy, used by both scripts)


def best_matches(train_vecs: np.ndarray, test_vecs: np.ndarray, chunk: int = 4096) -> tuple[np.ndarray, np.ndarray]:
    """For each train vector: index of the most similar test vector, and that similarity.

    Done in chunks because the full train x test matrix (30k x 7.5k floats ~ 900 MB) is too big for RAM.
    """
    best_idx, best_sim = [], []
    for start in range(0, len(train_vecs), chunk):
        sims = train_vecs[start:start + chunk] @ test_vecs.T  # cosine similarities
        best_idx.append(sims.argmax(axis=1))
        best_sim.append(sims.max(axis=1))
    return np.concatenate(best_idx), np.concatenate(best_sim)


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--config", default="configs/data.yaml")
    parser.add_argument("--limit", type=int, help="only the first N products per split (quick test)")
    args = parser.parse_args()
    cfg = yaml.safe_load(open(args.config))
    d = cfg["dedupe"]
    image_dir = Path(cfg["resize"]["out_dir"])
    emb_dir = Path(d["emb_dir"])
    emb_dir.mkdir(parents=True, exist_ok=True)

    products = pd.read_csv(cfg["products"]["out_csv"])
    if args.limit:
        products = products.groupby("split").head(args.limit)

    device = pick_device()
    print("device:", device)
    model, preprocess, _ = load_clip(cfg["clip"]["model"], cfg["clip"]["pretrained"], device=device)

    vecs, ids = {}, {}
    for split in ["train", "test"]:
        ids[split] = products.loc[products["split"] == split, "id"].tolist()
        paths = [image_dir / f"{i}.jpg" for i in ids[split]]
        print(f"embedding {split}: {len(paths)} images")
        vecs[split] = embed_images(model, preprocess, paths, d["batch_size"], d["num_workers"], device)
        np.save(emb_dir / f"model_a_{split}.npy", vecs[split])
        json.dump(ids[split], open(emb_dir / f"model_a_{split}_ids.json", "w"))

    idx, sim = best_matches(vecs["train"], vecs["test"])
    report = pd.DataFrame({
        "train_id": ids["train"],
        "test_id": [ids["test"][i] for i in idx],
        "similarity": sim.round(4),
    }).sort_values("similarity", ascending=False)

    # How many would be dropped at different thresholds: shows how sensitive the choice of 0.95 is.
    for t in [0.90, 0.93, 0.95, 0.97, 0.99]:
        print(f"train images with a test match > {t}: {(report['similarity'] > t).sum()}")

    report.to_csv(d["matches_csv"], index=False)  # all pairs: used to calibrate the threshold by eye
    leaks = report[report["similarity"] > d["threshold"]]
    leaks.to_csv(d["report_csv"], index=False)
    print(f"{len(leaks)} leaks (> {d['threshold']}) written to {d['report_csv']}")


if __name__ == "__main__":
    main()
