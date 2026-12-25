"""Train Mini-CLIP (model B) with the contrastive loss. Week 5 adds --mode finetune.

Each epoch:  train on all photos  ->  validation Recall@5  ->  keep the best epoch.

Run (Kaggle GPU):  python src/train.py --config configs/minclip.yaml --image-dir <path>
Run (laptop test): python src/train.py --config configs/minclip.yaml --smoke
"""

import argparse
import math
import random
import time
from pathlib import Path

import numpy as np
import pandas as pd
import torch
import yaml
from torch.utils.data import DataLoader

from dataset import CaptionPairs, TokenizeBatch, load_captions
from loss import contrastive_loss
from model import build_minclip

ROOT = Path(__file__).resolve().parents[1]


def seed_everything(seed: int) -> None:
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)


def make_optimizer(model, cfg: dict) -> torch.optim.AdamW:
    """Two learning rates: small for the pretrained encoders, big for the new heads + scale."""
    encoders = list(model.image_encoder.parameters()) + list(model.text_encoder.parameters())
    new = list(model.image_proj.parameters()) + list(model.text_proj.parameters()) + [model.log_scale]
    return torch.optim.AdamW([{"params": encoders, "lr": cfg["lr_encoders"]},
                              {"params": new, "lr": cfg["lr_heads"]}],
                             weight_decay=cfg["weight_decay"])


def warmup_cosine(total_steps: int, warmup_frac: float):
    """lr multiplier per step: ramp 0 -> 1 during warmup, then a smooth cosine curve down to 0."""
    warmup = max(1, int(total_steps * warmup_frac))

    def factor(step: int) -> float:
        if step < warmup:
            return step / warmup
        return 0.5 * (1 + math.cos(math.pi * (step - warmup) / max(1, total_steps - warmup)))
    return factor


@torch.no_grad()
def recall_at_5(model, loader, device: str) -> float:
    """Text -> image: for each val caption, is its own photo in the top 5 of all val photos?

    One right answer per caption, so Recall@5 makes sense here (D-31).
    """
    model.eval()
    imgs, txts = [], []
    for pixels, ids, mask in loader:
        img, txt, _ = model(pixels.to(device), ids.to(device), mask.to(device))
        imgs.append(img.float())
        txts.append(txt.float())
    imgs, txts = torch.cat(imgs), torch.cat(txts)
    top5 = (txts @ imgs.T).topk(5, dim=1).indices            # 5 best photos per caption
    own = torch.arange(len(txts), device=device).unsqueeze(1)  # caption i belongs to photo i
    return (top5 == own).any(dim=1).float().mean().item()


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--config", default="configs/minclip.yaml")
    parser.add_argument("--image-dir", help="override data.image_dir (e.g. the Kaggle dataset path)")
    parser.add_argument("--captions-csv", help="override data.captions_csv")
    parser.add_argument("--leaks-csv", help="override data.leaks_csv")
    parser.add_argument("--batch-size", type=int, help="override train.batch_size (batch-size experiment)")
    parser.add_argument("--out-dir", help="override train.out_dir")
    parser.add_argument("--num-workers", type=int, help="override data.num_workers (Kaggle has 4 CPUs)")
    parser.add_argument("--max-steps", type=int, help="stop each epoch after this many steps (timing trial)")
    parser.add_argument("--smoke", action="store_true", help="laptop test: local images, 1 epoch, batch 16")
    args = parser.parse_args()

    cfg = yaml.safe_load(open(ROOT / args.config))
    data, train = cfg["data"], cfg["train"]
    for key in ("image_dir", "captions_csv", "leaks_csv"):
        if getattr(args, key):
            data[key] = getattr(args, key)
    if args.batch_size:
        train["batch_size"] = args.batch_size
    if args.out_dir:
        train["out_dir"] = args.out_dir
    if args.num_workers is not None:
        data["num_workers"] = args.num_workers
    if args.smoke:
        train.update(epochs=1, batch_size=16)
        data["num_workers"] = 0

    seed_everything(data["seed"])
    device = "cuda" if torch.cuda.is_available() else "cpu"
    use_amp = device == "cuda"          # mixed precision: 16-bit maths on the GPU, ~2x faster

    model, preprocess, tokenizer = build_minclip(cfg["model"])
    model.to(device)
    collate = TokenizeBatch(tokenizer, cfg["model"]["max_text_tokens"])
    image_dir = ROOT / data["image_dir"]
    train_set = CaptionPairs(load_captions(data, "train", ROOT, args.smoke), image_dir, preprocess, fixed_caption=False)
    val_set = CaptionPairs(load_captions(data, "val", ROOT, args.smoke), image_dir, preprocess, fixed_caption=True)
    # drop_last: every training batch is full size, so every step has the same number of negatives
    train_loader = DataLoader(train_set, batch_size=train["batch_size"], shuffle=True, drop_last=True,
                              num_workers=data["num_workers"], collate_fn=collate)
    val_loader = DataLoader(val_set, batch_size=256, num_workers=data["num_workers"], collate_fn=collate)

    optimizer = make_optimizer(model, train)
    steps_per_epoch = min(len(train_loader), args.max_steps or len(train_loader))
    total_steps = train["epochs"] * steps_per_epoch
    scheduler = torch.optim.lr_scheduler.LambdaLR(optimizer, warmup_cosine(total_steps, train["warmup_frac"]))
    scaler = torch.amp.GradScaler("cuda", enabled=use_amp)   # keeps tiny 16-bit gradients from becoming 0

    out = ROOT / train["out_dir"]
    out.mkdir(parents=True, exist_ok=True)
    print(f"{len(train_set)} train / {len(val_set)} val photos | batch {train['batch_size']} | "
          f"{steps_per_epoch} steps/epoch | {device} | start loss should be ~log(batch) = "
          f"{math.log(train['batch_size']):.2f}", flush=True)

    history, best = [], -1.0
    for epoch in range(1, train["epochs"] + 1):
        model.train()
        start, losses = time.time(), []
        for step, (pixels, ids, mask) in enumerate(train_loader, start=1):
            pixels, ids, mask = pixels.to(device), ids.to(device), mask.to(device)

            # --- the training loop: 1 forward, 2 loss, 3 backward, 4 update ---
            with torch.autocast(device_type=device, dtype=torch.float16, enabled=use_amp):
                img, txt, scale = model(pixels, ids, mask)          # 1. photos + captions -> vectors
                loss = contrastive_loss(img, txt, scale)            # 2. how wrong are we?
            optimizer.zero_grad()
            scaler.scale(loss).backward()                           # 3. which way should each weight move?
            scaler.step(optimizer)                                  # 4. move them a little
            scaler.update()
            scheduler.step()                                        #    and adjust the learning rate

            losses.append(loss.item())
            if step % 50 == 0 or step == steps_per_epoch:
                print(f"  epoch {epoch} step {step}/{steps_per_epoch} loss {np.mean(losses[-50:]):.3f} "
                      f"| {(time.time() - start) / step:.2f} s/step", flush=True)
            if step == steps_per_epoch:
                break

        val_start = time.time()
        r5 = recall_at_5(model, val_loader, device)
        row = {"epoch": epoch, "train_loss": round(float(np.mean(losses)), 4), "val_recall@5": round(r5, 4),
               "scale": round(model.scale().item(), 2), "minutes": round((time.time() - start) / 60, 1),
               "val_minutes": round((time.time() - val_start) / 60, 1)}
        history.append(row)
        pd.DataFrame(history).to_csv(out / "history.csv", index=False)
        if r5 > best:                                               # keep only the best epoch
            best = r5
            torch.save(model.state_dict(), out / "minclip_best.pt")
        print(f"epoch {epoch}: {row}{'  <- best' if r5 == best else ''}", flush=True)

    print(f"done. best val Recall@5 = {best:.3f} -> {out / 'minclip_best.pt'}")


if __name__ == "__main__":
    main()
