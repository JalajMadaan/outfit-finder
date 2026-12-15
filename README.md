# Shaadi & Festival Outfit Finder

Text-and-photo search for Indian ethnic wear (sarees, lehengas, kurtas, sherwanis…) built on CLIP.
Type "sangeet ke liye pastel lehenga" or upload an outfit photo → top 5 matching products.

**Status:** Week 1 of 7 — setup + zero-shot baseline. Decisions and progress: [docs/DECISIONS.md](docs/DECISIONS.md).

## Models compared

| ID | Model | Role |
|----|-------|------|
| A | OpenAI CLIP ViT-B/32, zero-shot | Baseline |
| B | Mini-CLIP (ResNet-50 + DistilBERT), from scratch | Learning exercise |
| C | Model A fine-tuned on IndoFashion | Final model |

## First results (smoke test, 50 val images)

Zero-shot category accuracy of model A: top-1 44%, top-3 80%, top-5 84% (chance: 7%).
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
