# Shaadi & Festival Outfit Finder

Text-and-photo search for Indian ethnic wear (sarees, lehengas, kurtas, sherwanis…) built on CLIP.
Type "sangeet ke liye pastel lehenga" or upload an outfit photo → top 5 matching products.

**Status:** Week 3 of 7 — search + evaluation.

**New here? Read in this order:**
1. [docs/PROJECT_GOALS.md](docs/PROJECT_GOALS.md): the problem, what we're building, how we'll know it worked
2. [docs/ARCHITECTURE.md](docs/ARCHITECTURE.md): how it works, in plain words and diagrams
3. [docs/DECISIONS.md](docs/DECISIONS.md): why each choice was made (detailed log)

## Data pipeline (Week 2)

| Step | Script | Result |
|------|--------|--------|
| Balanced products table | `src/prepare_data.py` | 45,000 rows: 2,000 train / 500 val / 500 test per class |
| Title cleaning | `clean_title()` | brands, sizes, codes, "N/A" removed |
| Resize to 224 px | `src/resize_images.py` | on Kaggle |
| Train/test dedupe | `src/dedupe.py` | threshold 0.98 (calibrated by viewing pairs) → 1,017 leaks removed |
| VLM attributes | `src/attributes.py` (Qwen2.5-VL-7B) | colour / work / occasion for 36,483 images; audited ~88–94% |
| Captions | `src/captions.py` | 162k captions: template, label-checked title, attribute, Hinglish |
| Test queries | `src/make_queries.py` | 194 queries: category, colour, work/occasion, Hinglish |

## Models compared

| ID | Model | Role |
|----|-------|------|
| A | OpenAI CLIP ViT-B/32, zero-shot | Baseline |
| B | Mini-CLIP (ResNet-50 + DistilBERT), from scratch | Learning exercise |
| C | Model A fine-tuned on IndoFashion | Final model |

## First results (smoke test, 50 val images)

Zero-shot category accuracy of model A (`ViT-B-32-quickgelu`): top-1 46%, top-3 78%, top-5 82% (chance: 7%).
Full evaluation on the 7,500-image test set comes in Week 3.

## Setup

```bash
uv venv --python 3.11 .venv && source .venv/bin/activate
uv pip install -r requirements.txt
# set dataset_root in configs/data.yaml, then:
python src/make_sample.py --config configs/data.yaml
```

## Data

[IndoFashion](https://github.com/IndoFashion/IndoFashion) (Rajput & Aneja, CVPR Workshops 2021) — research use only.
Images are **not** in this repo; request access from the authors.
