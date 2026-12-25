# Shaadi & Festival Outfit Finder

Text-and-photo search for Indian ethnic wear (sarees, lehengas, kurtas, sherwanis…), built on CLIP.
Type *"shaadi ke liye laal lehenga"* or upload an outfit photo → see the 5 best-matching products.

**Status:** Weeks 1–4 done; next: Week 5 (fine-tune CLIP). **Try UI 1 (plain CLIP): https://outfit-finder-ui1.streamlit.app**
**How it works:** [docs/ARCHITECTURE.md](docs/ARCHITECTURE.md) (plain words + diagrams) · **Why each choice:** [docs/DECISIONS.md](docs/DECISIONS.md)

---

## The problem

Searching for Indian ethnic wear online is hard:

- Shoppers describe **occasions and looks**, not product codes: *"something for my cousin's sangeet"*, *"maroon zari saree"*.
- They mix **Hindi and English**: *"shaadi ke liye laal lehenga"*, *"gents kurta"*.
- Product titles are **messy or missing**: in our data, 8% have no title and many just say "Women's Saree".
- General AI models know Western fashion but not **Indian garments**. Off-the-shelf CLIP confuses palazzos with dhoti pants and lehengas with gowns.

## What we're building

1. **Text search** (English or Hinglish) → the 5 best-matching products.
2. **Photo search**: upload a photo → similar products.
3. **Photo + change**: a photo plus *"in blue"* → similar products in blue.

Delivered as two web apps:

| App | Shows |
|-----|-------|
| **UI 1** ([live](https://outfit-finder-ui1.streamlit.app)) | Plain CLIP, no training: what you get out of the box |
| **UI 2** | Plain vs fine-tuned CLIP side by side, photo search, results table |

## Models compared

| ID | Model | Role |
|----|-------|------|
| A | OpenAI CLIP ViT-B/32, used as-is | Baseline |
| B | Mini-CLIP (ResNet-50 + DistilBERT), built from scratch | Learn how CLIP works inside |
| C | Model A fine-tuned on our captions | Final model |

## How we'll know it worked

All models are scored on the **same 194 test searches** over **7,500 test products never used in training**.

| Goal | Measured by |
|------|-------------|
| Fine-tuned CLIP (C) finds the right products more often than plain CLIP (A) | Precision@5, MRR, NDCG@10, overall and per search type |
| It understands colour, decoration and occasion, not just garment type | Scores on colour and work/occasion searches, reported separately |
| It understands Hinglish | A separate score on the 41 Hinglish searches |
| The demo shows a clear before/after | 10 demo searches: plain CLIP passes 5, fails 5; the aim is for C to pass the ones A fails |
| It doesn't forget general knowledge | Flickr8k photo-search score before vs after fine-tuning should barely drop |
| The results are honest | No test photo (or copy) in training; labels audited; every number computed by code, never judged by eye |

Targets are comparisons with plain CLIP's score, measured in Week 3, not made-up numbers.

**Why no Recall@5 on the searches?** Every test search has 20–500 right answers but the shopper sees 5, so Recall@5 could never go above 1–25%. Precision@5 ("how many of the 5 shown are right?") matches what the shopper sees. Recall@5 is used only where each query has one right answer (choosing the best training epoch, the Flickr8k check). F1 is used for garment classification, where precision and recall both make sense.

**Experiments along the way:** does a bigger batch help? More training data (25% / 50% / 100%)? AI-written captions? Exact vs approximate search (Flat vs HNSW): how much speed for how much accuracy?

## Results so far

- **Zero-shot (50 val images):** plain CLIP names the garment correctly 46% of the time first try, and 82% within its top 5 guesses (random: 7%).
- **Data pipeline (Week 2):** 28,983 clean training products, 1,017 near-copies of test photos removed, 162k captions, 194 test searches.
- **Search:** model A's index of 7,500 products is built; a search takes under 1 ms.
- **Models A (plain CLIP) and B (Mini-CLIP, built and trained by us) on the 194 test searches** (Precision@5 / MRR@10 / NDCG@10 / demo pass):

| Searches | # | A: plain CLIP | B: Mini-CLIP |
|---|---|---|---|
| All | 194 | 0.480 / 0.605 / 0.473 / 43% | **0.718 / 0.798 / 0.699 / 66%** |
| Category | 78 | 0.600 / 0.699 / 0.591 / 59% | **0.862 / 0.917 / 0.850 / 87%** |
| Colour | 61 | 0.508 / 0.657 / 0.497 / 44% | **0.754 / 0.829 / 0.721 / 67%** |
| Craft / occasion | 55 | 0.280 / 0.414 / 0.279 / 20% | **0.473 / 0.596 / 0.459 / 33%** |
| Hinglish | 41 | 0.341 / 0.469 / 0.354 / 24% | **0.722 / 0.792 / 0.685 / 66%** |

  Plain CLIP knows "lehenga" and "dupatta" but fails "salwar", "palazzo", "chunni" and "saree petticoat" (0/5), and is weakest on craft/occasion and Hinglish. The wording matters: "palazzo" scores 0/5, "palazzo pants" 5/5. Scores computed by `src/evaluate.py`, cross-checked with `ranx` (identical).

  **Batch-size experiment (Mini-CLIP):** batch 128 vs 32 → P@5 0.718 vs 0.691; the drop is on colour, craft/occasion and Hinglish (similar-looking products), garment type unchanged. Small and borderline (95% interval of the gap [0.000, 0.054], one run each), but in the expected direction: more negatives per step help separate similar items.

  **Why the small hand-built model B beats CLIP here (checked, not leakage):** no test photo or near-copy is in training; B also wins on the 163 searches that never appear as a training caption (0.70 vs 0.47). B is a *specialist*: it learned these 15 garment types, our caption style and our Hinglish phrasing from 29k shop photos, while CLIP is a generalist. Caveats: colour/occasion answers come from the same Qwen labels B trained on (shared label bias), and B knows nothing outside this catalogue ("a dog" returns mojaris). Week 5's fine-tuned CLIP (C) should combine both.
- **Demo searches (10):** model A passes lehenga, men's kurta, dulhe ki sherwani, blue saree, printed palazzo, and fails salwar, safed kurta gents, gulabi lehenga, men's mojari for wedding, shaadi ke liye laal saree. Each fail is paired with a pass, and every fail's words appear in the training captions, so fine-tuning has a fair chance to fix it. **Model B** fixes 4 of A's 5 fails (safed kurta gents, gulabi lehenga, men's mojari for wedding, shaadi ke liye laal saree) but breaks 2 of A's passes (blue saree 0.6, printed palazzo 0.4); salwar still fails (0.6, top-1 wrong).

## Data pipeline (Week 2)

| Step | Script | Result |
|------|--------|--------|
| Balanced products table | `src/prepare_data.py` | 45,000 rows: 2,000 train / 500 val / 500 test per class |
| Title cleaning | `clean_title()` | brands, sizes, codes, "N/A" removed |
| Resize to 224 px | `src/resize_images.py` | on Kaggle |
| Train/test dedupe | `src/dedupe.py` | threshold 0.98 (calibrated by viewing pairs) → 1,017 leaks removed |
| AI attributes | `src/attributes.py` (Qwen2.5-VL-7B) | colour / work / occasion for 36,483 images; audited ~88–94% |
| Captions | `src/captions.py` | 162k captions: template, label-checked title, attribute, Hinglish |
| Test searches | `src/make_queries.py` | 194: category, colour, work/occasion, Hinglish |

## Roadmap

| Week | Deliverable |
|------|-------------|
| 1 | Zero-shot notebook: how good is CLIP out of the box? ✅ |
| 2 | Clean, labelled, leak-free dataset + 194 test searches ✅ |
| 3 ✅ | Search index, scoring code, plain-CLIP scores, demo searches, **UI 1 live** |
| 4 | Mini-CLIP trained and scored |
| 5 | Fine-tuned CLIP, experiments, weights on Hugging Face |
| 6 | Full comparison, photo search, **UI 2 live**, Flat vs HNSW |
| 7 | "Photo + change" search, final write-up |

**Not in scope:** a real shop (cart, payments, live catalogue), real users or click data, or huge scale (7,500 products; scaling is discussed, not built).

## What this project covers

CLIP and contrastive learning · building a clean, leak-free dataset · using a vision-language model as a labeller and auditing it · vector search (FAISS) · search metrics (Precision@K, Recall@K, MRR, NDCG) · configs, tests, Git, cloud GPU jobs, a decision log.

## Setup

```bash
uv venv --python 3.11 .venv && source .venv/bin/activate
uv pip install -r requirements.txt
bash tools/fix_macos_openmp.sh          # macOS only: lets torch and faiss run together
# set dataset_root in configs/data.yaml, then:
python src/make_sample.py --config configs/data.yaml
pytest tests/ -v
streamlit run apps/ui1_raw_clip.py      # UI 1: plain CLIP search, http://localhost:8501
```

## Data

[IndoFashion](https://github.com/IndoFashion/IndoFashion) (Rajput & Aneja, CVPR Workshops 2021). Research use only.
Images are **not** in this repo; request access from the authors.
