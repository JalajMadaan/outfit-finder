"""Turn catalogue images into vectors and build a FAISS index, one per model.

Why: search compares a query vector with every product vector. Computing the
image vectors once, offline, means a search only has to encode the query text.

FAISS IndexFlatIP = exact search by inner product. Our vectors are L2-normalised
(length 1), so inner product = cosine similarity.

Run (vectors already computed, e.g. model A from the dedupe run):
  python src/embed.py --config configs/embed.yaml --model a \
      --vectors data/embeddings/model_a_test.npy --ids data/embeddings/model_a_test_ids.json
Run (compute vectors; GPU on Kaggle):
  python src/embed.py --config configs/embed.yaml --model a
"""

import argparse
import json
from pathlib import Path

import numpy as np
import pandas as pd
import torch
import yaml
from PIL import Image
from torch.utils.data import DataLoader, Dataset


class ImageFiles(Dataset):
    """Loads and preprocesses images by path, so DataLoader can do it in parallel workers."""

    def __init__(self, paths: list[Path], preprocess):
        self.paths = paths
        self.preprocess = preprocess

    def __len__(self) -> int:
        return len(self.paths)

    def __getitem__(self, i: int) -> torch.Tensor:
        return self.preprocess(Image.open(self.paths[i]).convert("RGB"))


def pick_device() -> str:
    """Use the GPU if there is one (CUDA on Kaggle, MPS on Apple Silicon), else CPU."""
    if torch.cuda.is_available():
        return "cuda"
    if torch.backends.mps.is_available():
        return "mps"
    return "cpu"


def load_clip(model_name: str, pretrained: str, checkpoint: str | None = None, device: str = "cpu"):
    """Load CLIP (+ fine-tuned weights if a checkpoint is given). Returns model, preprocess, tokenizer."""
    import open_clip

    model, _, preprocess = open_clip.create_model_and_transforms(model_name, pretrained=pretrained)
    if checkpoint:
        model.load_state_dict(torch.load(checkpoint, map_location="cpu"))
    tokenizer = open_clip.get_tokenizer(model_name)
    return model.to(device).eval(), preprocess, tokenizer


@torch.no_grad()
def embed_images(model, preprocess, paths: list[Path], batch_size: int, num_workers: int, device: str) -> np.ndarray:
    """Return an (N, D) float32 array of L2-normalised image vectors."""
    loader = DataLoader(ImageFiles(paths, preprocess), batch_size=batch_size, num_workers=num_workers)
    chunks = []
    for i, batch in enumerate(loader):
        vecs = model.encode_image(batch.to(device)).float()
        chunks.append((vecs / vecs.norm(dim=-1, keepdim=True)).cpu().numpy())
        if (i + 1) % 20 == 0:
            print(f"  {(i + 1) * batch_size}/{len(paths)}", flush=True)
    return np.concatenate(chunks).astype("float32")


def load_image_model(model_cfg: dict, data_cfg: dict, device: str):
    """Image encoder + preprocessing for one model entry in configs/embed.yaml.

    type clip (default): OpenAI CLIP, optionally fine-tuned (model A, later C).
    type minclip: our Mini-CLIP (model B), weights from train.py.
    """
    if model_cfg.get("type") == "minclip":
        from model import build_minclip

        mcfg = yaml.safe_load(open(model_cfg["config"]))["model"]
        model, preprocess, _ = build_minclip(mcfg, pretrained=False)   # weights come from the checkpoint
        model.load_state_dict(torch.load(model_cfg["checkpoint"], map_location="cpu"))
        return model.to(device).eval(), preprocess
    model, preprocess, _ = load_clip(data_cfg["clip"]["model"], data_cfg["clip"]["pretrained"],
                                     model_cfg.get("checkpoint"), device)
    return model, preprocess


def build_index(vectors: np.ndarray):
    """Exact inner-product index. Checks the vectors are unit length, or IP would not be cosine."""
    import faiss

    norms = np.linalg.norm(vectors, axis=1)
    assert np.allclose(norms, 1.0, atol=1e-3), "vectors must be L2-normalised (inner product = cosine)"
    index = faiss.IndexFlatIP(vectors.shape[1])
    index.add(np.ascontiguousarray(vectors, dtype="float32"))
    return index


def main() -> None:
    import faiss

    parser = argparse.ArgumentParser()
    parser.add_argument("--config", default="configs/embed.yaml")
    parser.add_argument("--model", required=True, help="key in config models, e.g. a or c")
    parser.add_argument("--vectors", help="precomputed .npy (skip embedding)")
    parser.add_argument("--ids", help="json list of ids matching --vectors rows")
    parser.add_argument("--checkpoint", help="override the model's checkpoint path (e.g. on Kaggle)")
    parser.add_argument("--products", help="override products.csv path")
    parser.add_argument("--image-dir", help="override the resized-image folder")
    parser.add_argument("--out-dir", help="override out_dir")
    args = parser.parse_args()

    cfg = yaml.safe_load(open(args.config))
    data_cfg = yaml.safe_load(open(cfg["data_config"]))

    if args.vectors:
        vectors = np.load(args.vectors).astype("float32")
        ids = json.load(open(args.ids))
    else:
        products = pd.read_csv(args.products or data_cfg["products"]["out_csv"])
        ids = products.loc[products["split"] == cfg["split"], "id"].tolist()
        paths = [Path(args.image_dir or data_cfg["resize"]["out_dir"]) / f"{i}.jpg" for i in ids]
        device = pick_device()
        model_cfg = dict(cfg["models"][args.model])
        if args.checkpoint:
            model_cfg["checkpoint"] = args.checkpoint
        model, preprocess = load_image_model(model_cfg, data_cfg, device)
        print(f"embedding {len(paths)} {cfg['split']} images with model {args.model} on {device}")
        vectors = embed_images(model, preprocess, paths, cfg["batch_size"], cfg["num_workers"], device)
    assert len(vectors) == len(ids) == len(set(ids)), "one unique id per vector"

    index = build_index(vectors)
    out = Path(args.out_dir or cfg["out_dir"])
    out.mkdir(parents=True, exist_ok=True)
    faiss.write_index(index, str(out / f"model_{args.model}.index"))
    json.dump(ids, open(out / f"model_{args.model}_ids.json", "w"))
    print(f"index: {index.ntotal} vectors x {index.d} dims -> {out}/model_{args.model}.index (+ _ids.json)")


if __name__ == "__main__":
    main()
