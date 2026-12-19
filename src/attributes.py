"""Label product photos with colour, fabric, work and occasion using Qwen2.5-VL.

Why: many products have no useful title (3,742 are "N/A"), and titles rarely give
fabric or occasion. A vision-language model reads these from the pixels. The labels
feed training captions, and they are needed to score colour/occasion test queries.

How: show the model one photo + a prompt listing allowed values; it answers in JSON.
Answers are checked against the lists, anything else becomes "unknown".

Run (Kaggle GPU):
  python src/attributes.py --config configs/attributes.yaml --model 3b --split val --limit 100 \
      --products <products.csv> --image-dir <images_224 dir> --out attr_3b.csv
"""

import argparse
import json
import math
import re
import time
from pathlib import Path

import pandas as pd
import yaml

KEYS = ["colour", "fabric", "work", "occasion"]


def build_prompt(template: str, garment: str, choices: dict[str, list[str]]) -> str:
    """Fill the prompt with the garment name and the allowed values for each key."""
    lists = "\n".join(f"- {key}: {', '.join(choices[key])}" for key in KEYS)
    return template.format(garment=garment, lists=lists)


def parse_answer(text: str, choices: dict[str, list[str]], synonyms: dict[str, str] | None = None) -> dict[str, str]:
    """Pull the JSON out of the model's reply and keep only allowed values.

    Why so defensive: LLMs sometimes add words around the JSON, change case,
    or use a near-synonym ("festival" for "festive"). Synonyms are mapped first;
    anything still not in the list becomes "unknown", so every row has the same
    columns and only known values.
    """
    synonyms = synonyms or {}
    result = {key: "unknown" for key in KEYS}
    match = re.search(r"\{.*?\}", text, re.DOTALL)  # first {...} block
    if not match:
        return result
    try:
        answer = json.loads(match.group(0))
    except json.JSONDecodeError:
        return result
    for key in KEYS:
        value = str(answer.get(key, "")).strip().lower()
        value = synonyms.get(value, value)
        if value in choices[key]:
            result[key] = value
    return result


def pick_rows(products: pd.DataFrame, split: str, limit: int | None, seed: int) -> pd.DataFrame:
    """Rows of one split; with --limit, a class-balanced random sample (same rows every run)."""
    rows = products[products["split"] == split]
    if limit:
        per_class = math.ceil(limit / rows["class"].nunique())
        rows = rows.groupby("class").sample(per_class, random_state=seed).head(limit)
    return rows


def load_model(model_id: str, dtype: str):
    """Load Qwen2.5-VL and its processor. device_map='auto' spreads a big model over both T4s."""
    import torch
    from transformers import AutoModelForImageTextToText, AutoProcessor

    processor = AutoProcessor.from_pretrained(model_id)
    processor.tokenizer.padding_side = "left"  # batched generation needs left padding
    model = AutoModelForImageTextToText.from_pretrained(
        model_id, dtype=getattr(torch, dtype), device_map="auto"
    ).eval()
    return model, processor


def label_batch(model, processor, images: list, prompts: list[str], max_new_tokens: int) -> list[str]:
    """Run one batch through the model and return the raw text answers."""
    import torch

    texts = [
        processor.apply_chat_template(
            [{"role": "user", "content": [{"type": "image"}, {"type": "text", "text": p}]}],
            tokenize=False, add_generation_prompt=True,
        )
        for p in prompts
    ]
    inputs = processor(text=texts, images=images, return_tensors="pt", padding=True).to(model.device)
    with torch.no_grad():
        out = model.generate(**inputs, max_new_tokens=max_new_tokens, do_sample=False)  # greedy = repeatable
    new_tokens = out[:, inputs["input_ids"].shape[1]:]  # drop the prompt, keep the answer
    return processor.batch_decode(new_tokens, skip_special_tokens=True)


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--config", default="configs/attributes.yaml")
    parser.add_argument("--model", required=True, help="key in config models, e.g. 3b or 7b")
    parser.add_argument("--products", required=True)
    parser.add_argument("--image-dir", help="folder with {id}.jpg (224 px resized images)")
    parser.add_argument("--dataset-root", help="original IndoFashion folder: use full-resolution images instead")
    parser.add_argument("--split", default="val")
    parser.add_argument("--limit", type=int)
    parser.add_argument("--exclude", help="csv whose first column lists ids to skip (e.g. leaks.csv: never used in training)")
    parser.add_argument("--out", required=True)
    args = parser.parse_args()

    from PIL import Image

    if not (args.image_dir or args.dataset_root):
        parser.error("give --image-dir (224 px) or --dataset-root (original resolution)")

    cfg = yaml.safe_load(open(args.config))
    class_names = yaml.safe_load(open(cfg["class_names_from"]))["class_names"]
    choices, synonyms = cfg["choices"], cfg.get("synonyms", {})

    rows = pick_rows(pd.read_csv(args.products), args.split, args.limit, cfg["seed"])
    if args.exclude:  # e.g. the 1,017 leaked train ids: they are dropped from training, so don't spend GPU on them
        skip = set(pd.read_csv(args.exclude).iloc[:, 0])
        print(f"excluding {rows['id'].isin(skip).sum()} ids from {args.exclude}")
        rows = rows[~rows["id"].isin(skip)]
    out = Path(args.out)
    # Resume: skip ids already in the output file, so a stopped run doesn't redo hours of work.
    done = set(pd.read_csv(out)["id"]) if out.exists() else set()
    rows = rows[~rows["id"].isin(done)]
    print(f"{len(rows)} {args.split} images to label ({len(done)} already done), model {args.model}", flush=True)
    if rows.empty:
        return

    t0 = time.time()
    model, processor = load_model(cfg["models"][args.model], cfg["dtype"])
    print(f"model loaded in {time.time() - t0:.0f}s")

    bs = cfg["batch_size"]
    t0 = time.time()
    for start in range(0, len(rows), bs):
        records = []
        batch = rows.iloc[start:start + bs]
        if args.dataset_root:  # original image: path column, e.g. images/val/123.jpeg
            paths = [Path(args.dataset_root) / p for p in batch["path"]]
        else:                  # resized image: {id}.jpg
            paths = [Path(args.image_dir) / f"{i}.jpg" for i in batch["id"]]
        images = [Image.open(p).convert("RGB") for p in paths]
        prompts = [build_prompt(cfg["prompt"], class_names[c], choices) for c in batch["class"]]
        for (_, row), raw in zip(batch.iterrows(), label_batch(model, processor, images, prompts, cfg["max_new_tokens"])):
            records.append({"id": row["id"], "class": row["class"], **parse_answer(raw, choices, synonyms), "raw": raw.strip()})
        # Append after every batch: a crash or timeout loses at most one batch.
        pd.DataFrame(records).to_csv(out, mode="a", header=not out.exists(), index=False)

        n = min(start + bs, len(rows))
        if n % 400 < bs or n == len(rows):  # a progress line about every 400 images
            rate = (time.time() - t0) / n
            print(f"  {n}/{len(rows)} ({n / len(rows):.0%}) | {rate:.2f} s/image | "
                  f"about {rate * (len(rows) - n) / 60:.0f} min left", flush=True)
    secs = time.time() - t0

    df = pd.read_csv(out)
    print(f"labelled {len(rows)} in {secs:.0f}s = {secs / len(rows):.2f} s/image -> {out} ({len(df)} rows total)")
    for key in KEYS:
        print(f"  {key:9s} unknown: {(df[key] == 'unknown').mean():.0%}")


if __name__ == "__main__":
    main()
