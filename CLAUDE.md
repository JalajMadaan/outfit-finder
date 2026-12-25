# CLAUDE.md — Shaadi & Festival Outfit Finder

Project brief for Claude Code. Read this fully before helping. The full plan with reasoning lives in the shared doc "Shaadi & Festival Outfit Finder: Learn CLIP in 7 Weeks".

## 1. What this project is

A text-and-photo search engine for Indian ethnic wear (sarees, lehengas, kurtas, sherwanis…), built on CLIP.
A shopper types "sangeet ke liye pastel lehenga" or uploads an outfit photo and gets the top 5 matching products.

Two apps:

- **UI 1 — raw model:** OpenAI CLIP ViT-B/32, used as-is (zero-shot). Shows 10 demo queries: 5 pass, 5 fail.
- **UI 2 — fine-tuned model:** the same ViT-B/32 fine-tuned on Indian ethnic wear. The same 10 queries side by side with UI 1, plus photo search and the results table.

Three models are compared on one held-out test set:

| ID | Model | Purpose |
|----|-------|---------|
| A | OpenAI CLIP ViT-B/32, zero-shot | Baseline, UI 1 |
| B | Mini-CLIP (ResNet-50 + DistilBERT + projection heads), written from scratch | Learning how CLIP works inside |
| C | Model A fine-tuned on our data | Final model, UI 2 |

## 2. How to help me (important)

I am building this **to learn**, and to be interview-ready on CLIP, contrastive learning, retrieval and evaluation.

- Explain the idea before writing code. Keep explanations short and plain.
- Work in small steps. One file or function at a time, then let me run it.
- For the core learning pieces — `loss.py`, the training loop in `train.py`, `metrics.py` — guide me to write them myself first. Give hints, then review my code. Only write the full version if I ask.
- For plumbing (data download, resizing, Streamlit layout, configs), you can write the code directly.
- After each step, tell me how to check that it worked (a print, a shape, a small test).
- Point out anything an interviewer might ask about the step we just did.
- Prefer simple, readable code over clever code. No new heavy dependencies without asking.
- Keep `docs/DECISIONS.md` up to date: after each step add a progress-log row, a decision record for any new choice, and update the tooling table / how-to.
- Keep `README.md` (problem, goals, results, roadmap) and `docs/ARCHITECTURE.md` (plain-language big picture) in sync when a step finishes or the structure changes.

## 3. Fixed decisions

| Decision | Choice |
|----------|--------|
| CLIP library | `open_clip_torch`: `open_clip.create_model_and_transforms("ViT-B-32-quickgelu", pretrained="openai")`. The `-quickgelu` name matches the activation OpenAI trained with (plain `"ViT-B-32"` gives a mismatch warning and a slightly different model). Model name lives in `configs/data.yaml` → `clip` |
| Fine-tuning | Symmetric contrastive (InfoNCE) loss, same as pretraining (FLYP style). lr 1e-5, weight decay 0.1, AdamW, cosine schedule with warmup, batch 128, 5 epochs, mixed precision (`torch.autocast`). Keep best epoch by validation Recall@5 |
| Mini-CLIP | `timm` ResNet-50 (ImageNet weights) + Hugging Face DistilBERT, linear projections to 256-d, L2 normalised, learnable temperature (init 1/0.07, clamped) |
| Search | `faiss-cpu`, `IndexFlatIP`, vectors L2-normalised (inner product = cosine). One index per model |
| UI | Streamlit; hosted on Streamlit Community Cloud |
| Training compute | Kaggle Notebooks (free T4/P100, ~30 GPU h/week). Colab free as backup |
| Model storage | Hugging Face Hub model repo |
| Tracking | Weights & Biases (optional) |
| Python | 3.11 |

## 4. Data

**Main dataset: IndoFashion** (106k images, 15 classes; train 91,166 / val 7,500 / test 7,500, 500 per class).
JSON fields per item: `image_url`, `image_path`, `brand`, `product_title`, `class_label`.
Classes: saree, women kurta, leggings & salwar, palazzo, lehenga, dupatta, blouse, gown, dhoti pants, petticoats, women mojari, men kurta, nehru jacket, sherwani, men mojari.

- Training: a 30k subset of train (2,000 per class).
- Validation: IndoFashion val.
- **Search catalogue + scoring: the 7,500 IndoFashion test images.**

**Extra data:** none. Myntra (`ashraq/fashion-product-images-small`) was dropped: 60×80 px images, and we use one dataset everywhere (see `docs/DECISIONS.md` D-14). Local smoke tests use ~50 IndoFashion **val** images; never develop on test.

**Forgetting check:** 500 Flickr8k images + captions.

### Files (all in `data/`, images stay on Kaggle / never in git)

- `products.csv`: `id, path, split, class, title, brand`
- `captions.csv`: `id, caption, source` (source = `title` | `template` | `vlm` | `hinglish`). Several rows per product allowed.
- `attributes.csv` (test) / `attributes_train.csv`: `id, class, colour, fabric, work, occasion, raw` (from Qwen2.5-VL-7B; `unknown` allowed). Fabric is NOT used (D-25). Audited: colour ~88%, coarse work ~88%, occasion ~94%
- `test_queries.jsonl`: one per line: `{"qid": 17, "query": "maroon saree", "type": "category|colour|craft_occasion", "relevant": ["img_0412", ...]}`
- `demo_queries.json`: the 10 demo queries with expected pass/fail for model A

### Data rules (never break these)

1. **No leakage:** no test image, or near-duplicate of one, may appear in training. Dedupe with CLIP similarity > **0.98** across train/test (plan said 0.95; calibrated by viewing pairs, see `docs/DECISIONS.md` D-18). Leaks listed in `data/leaks.csv` (1,017 train ids) and must be excluded from training.
2. Captions must never contradict the true `class_label`.
3. Remove brand names, sizes and product codes from titles before using them as captions.
4. Never commit images, model weights, or API keys/tokens to git. Use `.env` (git-ignored) for secrets.

## 5. Evaluation

Implemented in `src/metrics.py` (by me) and checked against `ranx`. Run by `src/evaluate.py` for each model on `test_queries.jsonl`.

- On the 194 test queries: **Precision@5, MRR, NDCG@10** (binary relevance), reported overall and per query type, plus a Hinglish-only Precision@5. **No Recall@5 here:** every query has 20–500 relevant products, so Recall@5 is capped at 1–25% and says little (D-31).
- Recall@5 is used only where each query has one right answer: validation epoch selection (caption → its own image) and the Flickr8k forgetting check.
- Category accuracy: zero-shot prompts `"a photo of a {class}"` over 15 classes + confusion matrix + macro-F1 (per-class precision/recall make sense here).
- Forgetting check: Flickr8k text→image Recall@5 for A vs C.
- **Demo pass rule:** a query passes if the top-1 product is relevant AND at least 3 of the top 5 are relevant. Computed from labels, never judged by eye.
- Output: `results/results.csv` + a markdown table pasted into the README.

## 6. Repo layout

```
outfit-finder/
├── CLAUDE.md
├── README.md
├── requirements.txt
├── configs/             # finetune.yaml, minclip.yaml
├── data/                # csv/jsonl files only
├── notebooks/           # 01_zero_shot, 02_error_analysis
├── src/
│   ├── prepare_data.py  # download, resize to 224 px, dedupe, clean titles
│   ├── attributes.py    # Qwen2.5-VL -> attributes.csv; text LLM -> Hinglish captions
│   ├── model.py         # mini-CLIP
│   ├── loss.py          # symmetric contrastive loss
│   ├── train.py         # --mode minclip | finetune
│   ├── embed.py         # images -> vectors -> FAISS index per model
│   ├── search_service.py# search_text(query, model, k), search_image(img, model, k)
│   ├── metrics.py
│   └── evaluate.py
├── apps/
│   ├── ui1_raw_clip.py
│   └── ui2_finetuned_clip.py
├── tests/               # pytest: loss shapes, metric values on toy data, no-leakage check
└── indexes/             # model_a.index, model_c.index, ids.json
```

Actual additions (see `docs/ARCHITECTURE.md` for the full current map): `docs/` (ARCHITECTURE.md, DECISIONS.md), `kaggle/<job>/` (one folder per GPU job: notebook + kernel-metadata.json, pushed with the Kaggle CLI), `tools/` (audit_app.py, fix_macos_openmp.sh), and pipeline steps split into separate scripts in `src/` (prepare_data, resize_images, dedupe, show_pairs, attributes, captions, make_queries, embed).

Code style: small functions, type hints, docstrings that explain *why*. Config values in YAML, not hard-coded. Every script runnable as `python src/<script>.py --config configs/<file>.yaml`. Seed everything (`seed=42`).

## 7. UI specs

Both apps import `search_service.py`; the UI never touches FAISS or models directly (mirrors an industry search API).
Both load the text encoder + FAISS index + thumbnails once with `@st.cache_resource`. Image vectors are pre-computed on Kaggle; the apps run on CPU within ~2.7 GB RAM.

**UI 1 (`apps/ui1_raw_clip.py`) — raw model A**
- Title + one line explaining it is zero-shot OpenAI CLIP.
- 10 demo query buttons + a free-text search box.
- Top-5 product thumbnails with similarity scores and class labels.
- Green/red pass badge per demo query (from labels).

**UI 2 (`apps/ui2_finetuned_clip.py`) — fine-tuned model C**
- Tab 1 "Compare": same 10 demo queries + search box; model A and model C results side by side with pass badges.
- Tab 2 "Photo search": upload an image → model C image encoder → top 5.
- Tab 3 "Photo + change" (Week 7): image + text like "in blue"; baseline = normalise(img_vec + text_vec).
- Tab 4 "Results": the results table and confusion matrices.
- Model C weights downloaded from Hugging Face Hub at startup.

## 8. Workflow

1. Write and test code locally in VS Code on ~50 images (CPU).
2. Push to GitHub.
3. On Kaggle (GPU on): `!git clone <repo>` → `!pip install -r requirements.txt` → `!python src/train.py --config configs/finetune.yaml`. Data attached as a private Kaggle Dataset. Long jobs via "Save Version → Save & Run All".
4. Checkpoint every epoch to `/kaggle/working`; push final weights to Hugging Face Hub.
5. Deploy apps from GitHub to Streamlit Community Cloud.

## 9. Weekly plan and status

Update the checkboxes as we go so Claude Code knows where we are.

- [x] **Week 1** — Understand CLIP; accounts; repo; zero-shot notebook; request IndoFashion access (repo: https://github.com/JalajMadaan/outfit-finder)
- [x] **Week 2** — Dataset: download subset, resize, dedupe, captions, attributes, Hinglish queries, 60 category queries (done 2026-12-19; also 93 attribute + 41 Hinglish test queries → 194 total)
- [x] **Week 3** — `embed.py`, FAISS, `metrics.py`, 90 more test queries, row A, pick demo queries, **UI 1 deployed** (done 2026-12-22: https://outfit-finder-ui1.streamlit.app)
- [x] **Week 4** — Mini-CLIP (`model.py`, `loss.py`, `train.py --mode minclip`), row B, batch-size experiment (done 2026-12-25: B P@5 0.718 vs A 0.480; batch 128 > 32 slightly)
- [ ] **Week 5** — Fine-tune (row C), data-size experiment (25/50/100%), forgetting check, upload to HF Hub
- [ ] **Week 6** — Re-pool labels, confusion matrices, photo search, **UI 2 deployed**, FAISS Flat vs HNSW
- [ ] **Week 7** — "Photo + change" baseline + small auto-built test, README, interview prep

Current week: **5**

**Where the data lives (Kaggle, private):** `jalajkumar007/outfit-finder-prepared` (224 px images, products.csv, leaks.csv, model A embeddings) and `jalajkumar007/outfit-finder-labels` (attributes_test.csv, attributes_train.csv, captions.csv, test_queries.jsonl). Locally: `data/` (git-ignored except test_queries.jsonl). Kaggle CLI token in `.env`.

## 10. Things to flag to me

- Any sign of test leakage or a suspiciously high score.
- Memory risk on the Streamlit free tier.
- Kaggle GPU-hour waste (idle notebooks, unnecessary full-data runs).
- Licence/terms issues: IndoFashion images are for research use — keep them out of the public repo.
