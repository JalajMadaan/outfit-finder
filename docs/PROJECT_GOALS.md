# Project goals: what we're building and why

## The problem

Shopping for Indian ethnic wear online is hard to search:

- Shoppers describe **occasions and looks**, not product codes: *"something for my cousin's sangeet"*, *"maroon zari saree"*.
- They mix **Hindi and English**: *"shaadi ke liye laal lehenga"*, *"gents kurta"*.
- Product titles are **messy or missing**: in our data, 8% of products have no title at all, and many only say "Women's Saree".
- General AI models know Western fashion well but struggle with **Indian garments**. Off-the-shelf CLIP confuses palazzos with dhoti pants and lehengas with gowns.

## What we're building

A **search engine for Indian ethnic wear** that understands what shoppers mean:

1. **Type a search** (English or Hinglish) → see the **5 best-matching products**.
2. **Upload a photo** → see **similar products**.
3. **"Photo + change"**: upload a photo and add *"in blue"* → similar products in blue.

Delivered as **two public web apps**:

| App | Shows |
|-----|-------|
| **UI 1** | Plain CLIP (no training): what you get out of the box |
| **UI 2** | Plain vs our fine-tuned CLIP **side by side**, plus photo search and the results table |

## How we'll know it worked

All models are scored on the **same 194 test searches** over **7,500 test products that were never used in training**.

| Goal | How we measure it |
|------|-------------------|
| **Fine-tuned CLIP (C) finds the right products more often than plain CLIP (A)** | Precision@5, MRR and NDCG@10, overall and per search type |
| **It understands colour, decoration and occasion**, not just garment type | Scores on colour and work/occasion searches, reported separately |
| **It understands Hinglish** | A separate score on the 41 Hinglish searches |
| **The demo shows a clear before/after** | 10 demo searches: plain CLIP passes 5 and fails 5; the aim is for fine-tuned CLIP to pass the ones plain CLIP fails |
| **It doesn't forget general knowledge** | A general photo-search test (Flickr8k) before and after fine-tuning: the score should barely drop |
| **The results are honest** | No test photo (or copy of one) in training; labels checked by an audit; all numbers computed by code, never judged by eye |

We'll know the real starting point once plain CLIP is scored in Week 3. The targets are **comparisons with that baseline**, not made-up numbers.

## Also part of the plan: understanding how it works inside

- **Mini-CLIP (model B):** a small CLIP built from scratch (image model + text model + the contrastive training loss), trained on our data. It won't beat the real CLIP, which learned from 400 million images, but building it shows *why* fine-tuning a big pretrained model is the smart choice.
- **Experiments:** does a bigger batch help? Does more training data help (25% / 50% / 100%)? Do the AI-written captions help? Exact vs approximate search (Flat vs HNSW): how much speed for how much accuracy?

## What this project is meant to teach

| Topic | Where it shows up |
|-------|-------------------|
| How CLIP and contrastive learning work | Zero-shot notebook, Mini-CLIP, fine-tuning |
| Building a clean dataset | Balancing, title cleaning, duplicate removal, leakage checks |
| Using a vision-language model as a labeller, and checking its quality | Qwen labels + blind audit |
| Vector search | FAISS index, Flat vs HNSW |
| Measuring search quality | Precision@K, Recall@K, MRR, NDCG, and when each misleads |
| Working like an engineer | Configs not hard-coded values, tests, Git, cloud GPU jobs, a decision log |

## Not in scope

- A real shop: no cart, payments or live product catalogue.
- Real users or click data: quality is measured with test searches, not A/B tests.
- Huge scale: 7,500 products. We discuss how it would scale (approximate search, sharding) but don't build it.

## Deliverables

| Week | Deliverable |
|------|-------------|
| 1 | Zero-shot notebook: how good is CLIP out of the box? ✅ |
| 2 | Clean, labelled, leak-free dataset + 194 test searches ✅ |
| 3 | Search index, scoring code, plain-CLIP scores, **UI 1 live** |
| 4 | Mini-CLIP trained and scored |
| 5 | Fine-tuned CLIP trained, experiments, weights on Hugging Face |
| 6 | Full comparison, photo search, **UI 2 live** |
| 7 | "Photo + change" search, final README, interview prep |
