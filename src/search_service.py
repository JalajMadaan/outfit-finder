"""The one front door to search: query (text or photo) -> top-k products.

Why a separate service: the UIs and evaluate.py only call search_text / search_image.
They never touch CLIP or FAISS, the way a shop's website calls a search API.
Swapping model A for model C (or Flat for HNSW) then changes nothing in the callers.

Flow:  query -> CLIP encoder -> normalise -> FAISS top-k -> ids -> add class, title, image link

Run:
  python src/search_service.py --model a --query "pink saree"
  python src/search_service.py --model a --query "shaadi ke liye laal lehenga" --k 10
"""

import argparse
from functools import cache
from pathlib import Path
from typing import Callable

import numpy as np
import pandas as pd
import yaml
from PIL import Image

ROOT = Path(__file__).resolve().parents[1]  # repo root, so it works from any folder (e.g. Streamlit)
CONFIG = "configs/embed.yaml"


class Searcher:
    """Holds everything one model needs to search: index, ids, encoders, product info.

    The encoders are passed in as functions so tests can use a fake encoder
    instead of loading CLIP.
    """

    def __init__(self, index, ids: list[str], encode_text: Callable, encode_image: Callable,
                 products: pd.DataFrame):
        assert index.ntotal == len(ids), "index rows and ids must line up"
        self.index = index
        self.ids = ids
        self.encode_text = encode_text
        self.encode_image = encode_image
        self.products = products.fillna("").set_index("id")  # empty titles/links load as NaN

    def search_vectors(self, queries: np.ndarray, k: int) -> list[list[dict]]:
        """Search many query vectors at once (evaluate.py uses this for all 194 queries)."""
        queries = queries / np.linalg.norm(queries, axis=1, keepdims=True)  # so inner product = cosine
        scores, rows = self.index.search(np.ascontiguousarray(queries, dtype="float32"), k)
        return [[self._result(r, s) for r, s in zip(row_ids, row_scores) if r != -1]
                for row_ids, row_scores in zip(rows, scores)]

    def _result(self, row: int, score: float) -> dict:
        pid = self.ids[row]
        info = self.products.loc[pid]
        return {"id": pid, "score": float(score), "class": info["class"],
                "title": info["title"], "image_url": info["image_url"]}


@cache  # load each model once per process; later calls reuse it
def get_searcher(model: str, config: str = CONFIG) -> Searcher:
    """Load the encoders, FAISS index, ids and product info for one model (a, b, c)."""
    import json

    import faiss
    import torch

    cfg = yaml.safe_load(open(ROOT / config))
    data_cfg = yaml.safe_load(open(ROOT / cfg["data_config"]))
    model_cfg = cfg["models"][model]

    if model_cfg.get("type") == "minclip":                    # model B: our Mini-CLIP
        from model import build_minclip

        mcfg = yaml.safe_load(open(ROOT / model_cfg["config"]))["model"]
        net, preprocess, hf_tokenizer = build_minclip(mcfg, pretrained=False)
        net.load_state_dict(torch.load(ROOT / model_cfg["checkpoint"], map_location="cpu"))
        net.eval()

        def tokenize(texts):
            t = hf_tokenizer(texts, padding=True, truncation=True,
                             max_length=mcfg["max_text_tokens"], return_tensors="pt")
            return t["input_ids"], t["attention_mask"]
        text_fn = lambda texts: net.encode_text(*tokenize(texts))
    else:                                                     # models A / C: OpenAI CLIP
        from embed import load_clip

        net, preprocess, clip_tokenizer = load_clip(data_cfg["clip"]["model"], data_cfg["clip"]["pretrained"],
                                                    model_cfg.get("checkpoint"), device="cpu")
        text_fn = lambda texts: net.encode_text(clip_tokenizer(texts))

    @torch.no_grad()
    def encode_text(texts: list[str]) -> np.ndarray:
        return text_fn(texts).float().numpy()

    @torch.no_grad()
    def encode_image(images: list[Image.Image]) -> np.ndarray:
        batch = torch.stack([preprocess(img.convert("RGB")) for img in images])
        return net.encode_image(batch).float().numpy()

    out = ROOT / cfg["out_dir"]
    index = faiss.read_index(str(out / f"model_{model}.index"))
    ids = json.load(open(out / f"model_{model}_ids.json"))
    catalogue = pd.read_csv(ROOT / cfg["catalogue"])   # committed, so it works on Streamlit Cloud
    return Searcher(index, ids, encode_text, encode_image, catalogue)


def search_text(query: str, model: str = "a", k: int = 5) -> list[dict]:
    """Top-k products for a text query, best first."""
    s = get_searcher(model)
    return s.search_vectors(s.encode_text([query]), k)[0]


def search_texts(queries: list[str], model: str = "a", k: int = 5) -> list[list[dict]]:
    """Top-k for many text queries in one go (faster than a loop)."""
    s = get_searcher(model)
    return s.search_vectors(s.encode_text(queries), k)


def search_image(image: Image.Image, model: str = "a", k: int = 5) -> list[dict]:
    """Top-k products for an uploaded photo, best first."""
    s = get_searcher(model)
    return s.search_vectors(s.encode_image([image]), k)[0]


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--model", default="a")
    parser.add_argument("--query", required=True)
    parser.add_argument("--k", type=int, default=5)
    args = parser.parse_args()

    for rank, r in enumerate(search_text(args.query, args.model, args.k), start=1):
        print(f"{rank}. {r['score']:.3f}  {r['class']:<18} {r['id']:<11} {r['title'][:60]}")


if __name__ == "__main__":
    main()
