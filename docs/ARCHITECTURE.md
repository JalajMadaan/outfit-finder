# Architecture — Shaadi & Festival Outfit Finder

**One line:** a search engine for Indian ethnic wear. A shopper types *"shaadi ke liye laal lehenga"* (or uploads a photo) and gets the 5 best-matching products. It is built on **CLIP**, a model that puts images and text into the same vector space, so "find products for this text" becomes "find the nearest image vectors".

This page is the **big picture** (what, how, where). The detailed **why** behind every choice is in [DECISIONS.md](DECISIONS.md) (decision records D-01 … D-29).

---

## 1. The idea in one picture

```mermaid
flowchart LR
    Q["Shopper query<br/>'pink saree'"] --> TE["CLIP text encoder"]
    TE --> QV["query vector<br/>(512 numbers)"]
    QV --> F["FAISS index<br/>7,500 product vectors"]
    F --> R["Top 5 products"]
    IMG["7,500 catalogue images"] -.->|"encoded once, offline"| IE["CLIP image encoder"]
    IE -.-> F
```

- **Offline (once):** every catalogue image → CLIP image encoder → vector → stored in a FAISS index.
- **Online (each search):** query text → CLIP text encoder → vector → FAISS returns the closest product vectors (cosine similarity).
- **Fine-tuning** teaches CLIP Indian ethnic wear (garments, colours, occasions, Hinglish), so the vectors for "lehenga" and lehenga photos end up closer together.

---

## 2. Three models compared on the same test set

| Model | What it is | Role | Status |
|-------|-----------|------|--------|
| **A** | OpenAI CLIP ViT-B/32 (`ViT-B-32-quickgelu`), used as-is | Zero-shot baseline, UI 1 | ✅ index built |
| **B** | Mini-CLIP: ResNet-50 (images) + DistilBERT (text) + projection heads, written from scratch | Learn how CLIP works inside | Week 4 |
| **C** | Model A fine-tuned on our captions (same contrastive loss as pretraining) | Final model, UI 2 | Week 5 |

---

## 3. End-to-end pipeline

```mermaid
flowchart TD
    subgraph W1["Week 1 · Explore"]
        Z["notebooks/01_zero_shot.ipynb<br/>CLIP zero-shot on 50 images<br/>top-1 46%"]
    end
    subgraph W2["Week 2 · Data pipeline"]
        P["prepare_data.py<br/>balanced 45k products + clean titles"] --> RS["resize_images.py<br/>224 px"]
        RS --> D["dedupe.py<br/>remove 1,017 train↔test near-copies"]
        D --> AT["attributes.py · Qwen2.5-VL-7B<br/>colour / work / occasion per image"]
        AT --> CP["captions.py<br/>162k captions incl. Hinglish"]
        AT --> MQ["make_queries.py<br/>194 test queries"]
    end
    subgraph W3["Week 3 · Search + evaluation"]
        E["embed.py<br/>vectors → FAISS index"] --> SS["search_service.py<br/>search_text / search_image"]
        SS --> EV["metrics.py + evaluate.py<br/>Precision@5, MRR, NDCG…"]
        SS --> U1["UI 1 (Streamlit)"]
    end
    subgraph W45["Weeks 4–5 · Training"]
        TB["train.py --mode minclip → model B"]
        TC["train.py --mode finetune → model C"]
    end
    subgraph W67["Weeks 6–7 · Ship"]
        U2["UI 2: A vs C side by side,<br/>photo search, results"]
    end
    Z --> P
    CP --> TB & TC
    MQ --> EV
    TB & TC --> E
    E --> U2
```

| Step | Code | Runs on | Input → Output | Status |
|------|------|---------|----------------|--------|
| 0. Zero-shot look | `notebooks/01_zero_shot.ipynb` | Laptop | 50 val images → accuracy 46/78/82% (top-1/3/5) | ✅ |
| 1. Products table | `src/prepare_data.py` | Laptop / Kaggle | IndoFashion JSON → `products.csv` (2,000/500/500 per class) | ✅ |
| 2. Resize | `src/resize_images.py` | Kaggle (CPU) | 45k images → 224 px | ✅ |
| 3. Dedupe | `src/dedupe.py`, `src/show_pairs.py` | Kaggle (GPU) | CLIP vectors → `leaks.csv` (threshold 0.98, checked by eye) | ✅ |
| 4. Attributes | `src/attributes.py` | Kaggle (GPU, 2× T4) | images → colour/work/occasion (audited ~88–94%) | ✅ |
| 5. Captions | `src/captions.py` | Laptop | titles + attributes → `captions.csv` (template, title, attribute, Hinglish) | ✅ |
| 6. Test queries | `src/make_queries.py` | Laptop | class labels + attributes → `test_queries.jsonl` (194) | ✅ |
| 7. Index | `src/embed.py` | Laptop (A) / Kaggle (C) | vectors → `indexes/model_a.index` | ✅ |
| 8. Search API | `src/search_service.py` | Laptop / app | query → top-k products | Week 3 |
| 9. Metrics | `src/metrics.py`, `src/evaluate.py` | Laptop | 194 queries → `results/results.csv` | Week 3 |
| 10. Training | `src/model.py`, `src/loss.py`, `src/train.py` | Kaggle (GPU) | captions → models B, C | Weeks 4–5 |
| 11. Apps | `apps/ui1_raw_clip.py`, `apps/ui2_finetuned_clip.py` | Streamlit Cloud | search_service → web UI | Weeks 3, 6 |

---

## 4. Where things run

```mermaid
flowchart LR
    L["💻 Laptop · VS Code<br/>write code, tests,<br/>small smoke runs"] -->|git push| G["GitHub<br/>source of truth for code"]
    L -->|"kaggle kernels push<br/>(Kaggle CLI)"| K["Kaggle · free GPU<br/>notebooks clone GitHub,<br/>run src/ scripts"]
    G -->|git clone| K
    K -->|outputs saved as| KD["Kaggle datasets (private)<br/>images, labels, captions,<br/>embeddings"]
    KD -->|kaggle download| L
    K -.->|"model C weights (Week 5)"| HF["Hugging Face Hub"]
    G -.->|"deploy (Weeks 3, 6)"| S["Streamlit Cloud<br/>UI 1 & UI 2"]
    HF -.-> S
```

- **Code** lives only in GitHub. Kaggle notebooks are thin launchers: find data → `git clone` → run one `src/` script. Every result can be traced to a commit.
- **Data** (licensed IndoFashion images and anything derived from titles) never goes to GitHub. It stays on Kaggle (private datasets) and in the git-ignored `data/` folder on the laptop.
- **GPU work** (dedupe, Qwen labelling, training) runs on Kaggle. Everything else runs on the laptop.

---

## 5. Folder structure

```
festive_outfit_finder/
├── README.md              ← start here: what it is + results
├── CLAUDE.md              ← project brief and fixed rules (for Claude Code)
├── requirements.txt       ← pinned libraries, one comment each
│
├── docs/
│   ├── ARCHITECTURE.md    ← this page: the big picture
│   └── DECISIONS.md       ← why each choice was made + progress log + how-to
│
├── configs/               ← every setting lives here, not in code
│   ├── data.yaml          ← dataset path, CLIP model, resize, dedupe, class names
│   ├── attributes.yaml    ← Qwen prompt, allowed values, synonyms
│   ├── captions.yaml      ← caption templates, garment words, Hinglish words
│   ├── queries.yaml       ← test query phrasings and selection rules
│   └── embed.yaml         ← which model → which index
│
├── src/                   ← the pipeline, one script per step (run in this order)
│   ├── prepare_data.py    ← 1. products.csv + title cleaning
│   ├── resize_images.py   ← 2. 224 px images
│   ├── dedupe.py          ← 3. train↔test near-copies   (show_pairs.py: view them)
│   ├── attributes.py      ← 4. Qwen2.5-VL labels
│   ├── captions.py        ← 5. training captions
│   ├── make_queries.py    ← 6. test queries
│   ├── embed.py           ← 7. vectors → FAISS index
│   └── make_sample.py     ← helper: 50 val images for local tests
│
├── notebooks/
│   └── 01_zero_shot.ipynb ← first experiment: CLIP with no training
│
├── kaggle/                ← GPU jobs, one folder each (notebook + kernel-metadata.json)
│   ├── prepare_data/      ← steps 1–3 on the full dataset
│   ├── attributes_trial/  ← Qwen 3B vs 7B, prompt v1 vs v2 (100 val images)
│   ├── attributes_test/   ← Qwen labels for 7,500 test images
│   └── attributes_train/  ← Qwen labels for 28,983 train images
│
├── tests/                 ← pytest: title cleaning, Qwen answer parsing, captions, FAISS
├── tools/                 ← helpers that aren't part of the pipeline
│   ├── audit_app.py       ← Streamlit app for blind label checks
│   └── fix_macos_openmp.sh← macOS-only torch+faiss fix
│
├── data/                  ← CSV/JSONL outputs (git-ignored except test_queries.jsonl)
└── indexes/               ← FAISS indexes (git-ignored)
```

Coming in later weeks: `src/search_service.py`, `src/metrics.py`, `src/evaluate.py`, `src/model.py`, `src/loss.py`, `src/train.py`, `apps/`, `results/`.

---

## 6. Data

| Item | Count | Source |
|------|-------|--------|
| Dataset | IndoFashion: 106k images, 15 classes (research licence) | Rajput & Aneja, CVPR Workshops 2021 |
| Train | 30,000 (2,000 per class) − 1,017 leaks = **28,983** | balanced subset |
| Val | 7,500 (500 per class) | used to pick the best training epoch |
| Test | 7,500 (500 per class) | search catalogue + final scores only |
| Attributes | colour, work, occasion for test + train | Qwen2.5-VL-7B; fabric dropped |
| Captions | 162,021 (train + val only) | template · cleaned title · attribute · Hinglish |
| Test queries | 194 (153 English + 41 Hinglish) | category · colour · work/occasion |

**Data rules:** no test image (or near-copy) in training; captions never contradict the class label; titles cleaned of brands, sizes and codes; no images, weights or secrets in git.

---

## 7. Tech stack

| Tool | Used for | Why this one |
|------|----------|--------------|
| **PyTorch + open_clip** | CLIP models | Standard CLIP library; OpenAI weights in one call |
| **Qwen2.5-VL-7B** (Hugging Face transformers) | Labelling images with attributes | Open model, free on Kaggle GPUs, data stays private |
| **FAISS** | Vector search | Industry standard; exact Flat now, HNSW comparison in Week 6 |
| **Kaggle Notebooks + CLI** | Free GPUs (2× T4), private datasets | ~30 GPU h/week free; jobs pushed from the terminal |
| **Streamlit** | UIs + label audit tool | Python-only web apps, free hosting |
| **pandas, PyYAML, pytest** | Tables, configs, tests | Simple and widely known |
| **uv, Git, nbstripout** | Environment, version control, notebook hygiene | Fast installs; notebook outputs (dataset images) never committed |
| **Hugging Face Hub** | Model C weights | Week 5 |

---

## 8. Evaluation (Week 3)

All three models answer the same **194 test queries** over the same **7,500 test images**:

- **Category queries** (60 English + 18 Hinglish): relevant = the dataset's human class labels.
- **Colour / work / occasion queries** (93 English + 23 Hinglish): relevant = audited Qwen labels, reported separately.
- **Metrics:** Precision@5, Recall@K, MRR, NDCG@10, per query type, plus a Hinglish-only score.
- **Demo pass rule:** the top-1 result is relevant AND at least 3 of the top 5 are relevant.

---

## 9. Status

| Week | Focus | Status |
|------|-------|--------|
| 1 | CLIP basics, setup, zero-shot notebook | ✅ |
| 2 | Data pipeline (products, dedupe, Qwen labels, captions, queries) | ✅ |
| 3 | FAISS index ✅, search service, metrics, model A scores, UI 1 | 🔄 |
| 4 | Mini-CLIP (model B) | ⏭ |
| 5 | Fine-tune (model C), experiments | ⏭ |
| 6 | Full evaluation, photo search, UI 2, Flat vs HNSW | ⏭ |
| 7 | "Photo + change" search, README, interview prep | ⏭ |
