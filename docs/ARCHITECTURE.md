# How the Outfit Finder works

> **In one sentence:** you type *"shaadi ke liye laal lehenga"*, and the app shows the 5 products that match best, using an AI model (CLIP) that understands both pictures and words.

Why this page exists: to explain the whole project in a few minutes. For *what we are aiming for*, see the [README](../README.md). For *why* each choice was made, see [DECISIONS.md](DECISIONS.md).

---

## 1. The core idea

CLIP turns **any image** and **any text** into a list of 512 numbers (a **vector**). It was trained so that a photo and a sentence describing it get **similar vectors**.

So searching becomes simple:

```mermaid
flowchart LR
    A["You type<br/>'pink saree'"] --> B["CLIP turns it<br/>into a vector"]
    B --> C["Compare with the vectors<br/>of all 7,500 product photos"]
    C --> D["Show the 5<br/>closest products"]
```

- The product photos are turned into vectors **once, in advance**, and stored in a **FAISS index** (a fast lookup table for vectors).
- Each search only has to turn your text into a vector and look up the closest ones. That takes under 1 millisecond.

**The catch:** off-the-shelf CLIP learned from general internet photos. It knows "dress" well, but not "dhoti pants", "zari work" or "shaadi ke liye". So we **teach it Indian ethnic wear** (fine-tuning) and measure how much better it gets.

---

## 2. The journey, in 6 stages

```mermaid
flowchart LR
    S1["1 · Explore<br/>Try CLIP as-is"] --> S2["2 · Prepare data<br/>Clean, balance,<br/>remove duplicates"]
    S2 --> S3["3 · Label & describe<br/>AI labels colour, work,<br/>occasion; write captions"]
    S3 --> S4["4 · Search & measure<br/>Build index,<br/>score on 194 test searches"]
    S4 --> S5["5 · Train<br/>Mini-CLIP from scratch,<br/>fine-tune CLIP"]
    S5 --> S6["6 · Show<br/>Two web apps:<br/>before vs after"]
```

| Stage | What happens, in plain words | Where | Status |
|-------|------------------------------|-------|--------|
| **1. Explore** | Give CLIP 50 photos and 15 garment names, and see how often it picks the right one. **46% right first time** (random guessing: 7%) | Laptop notebook | ✅ |
| **2. Prepare data** | Take 45,000 products from the IndoFashion dataset, balance them (2,000 per garment type), clean messy titles, shrink images to 224 px, and **remove 1,017 training photos that were copies of test photos** | Kaggle (free GPU) | ✅ |
| **3. Label & describe** | A second AI (**Qwen**, which can look at images) labels every photo's colour, decoration and occasion (~90% accurate when checked). From that we write **162,000 captions** like *"a maroon zari work saree for a wedding"* and *"shaadi ke liye laal saree"*. We also write **194 test searches** with known right answers | Kaggle + laptop | ✅ |
| **4. Search & measure** | Put all 7,500 test photos into the search index, then score how often each search returns correct products | Laptop | ✅ |
| **5. Train** | Build a small CLIP from scratch (model B) to learn how it works inside, then fine-tune the real CLIP on our captions (model C) | Kaggle (GPU) | 🔄 Model B done (beats plain CLIP on our searches); model C in Week 5 |
| **6. Show** | App 1: plain CLIP. App 2: plain vs fine-tuned side by side, plus "search by photo" | Streamlit Cloud | 🔄 App 1 live, App 2 in Week 6 |

---

## 3. The three models we compare

| | Model | In one line |
|--|-------|-------------|
| **A** | OpenAI CLIP, as-is | The starting point: no training on our data |
| **B** | Mini-CLIP, built from scratch | A learning exercise: how CLIP works inside |
| **C** | CLIP fine-tuned on our captions | The final model, and hopefully much better than A |

All three are scored on **the same 194 searches over the same 7,500 test photos**, photos that were **never used for training**. That's what makes the comparison fair.

---

## 4. Where everything runs

```mermaid
flowchart LR
    L["Laptop<br/>write code & test"] -->|push code| G["GitHub<br/>all the code"]
    G -->|clone code| K["Kaggle<br/>free GPU jobs"]
    K -->|save results| D["Kaggle datasets<br/>images, labels, captions"]
    G -->|deploy| S["Streamlit<br/>web apps"]
```

- **Laptop:** writing code, tests, small trial runs.
- **GitHub:** the code (never the images: they're licensed for research only).
- **Kaggle:** anything that needs a GPU, like checking duplicates, AI labelling and training. Jobs are started from the laptop with one command.
- **Streamlit:** the public web apps (Weeks 3 and 6).

---

## 5. Folder map

```
festive_outfit_finder/
├── README.md        Start here
├── docs/            ARCHITECTURE (this page) · DECISIONS (why)
├── notebooks/       01_zero_shot: the first experiment
├── src/             The pipeline, one script per step
├── configs/         All settings (no numbers hidden in code)
├── kaggle/          GPU jobs, one folder each
├── tests/           Automatic checks for the code
├── apps/            The Streamlit web apps (UI 1, later UI 2)
├── tools/           Helpers (label-checking app, macOS fix)
├── data/            Generated tables (not in git)
├── indexes/         Search index + product table for the app
└── results/         Scores per model (results.csv, per-query files)
```

**`src/`, in the order things happen:**

| # | Script | Does |
|---|--------|------|
| 1 | `prepare_data.py` | Builds the product table and cleans titles |
| 2 | `resize_images.py` | Shrinks images to 224 px |
| 3 | `dedupe.py` | Finds training photos that copy test photos |
| 4 | `attributes.py` | Qwen labels colour, decoration, occasion |
| 5 | `captions.py` | Writes training captions (English + Hinglish) |
| 6 | `make_queries.py` | Writes the 194 test searches |
| 7 | `embed.py` | Builds the search index |
| 8 | `search_service.py` | The one front door to search: text or photo in, top 5 products out |
| 9 | `metrics.py` | Scores one search: Precision@5, MRR, NDCG@10 (and Recall@5 where it fits) |
| 10 | `evaluate.py` | Scores a model on all 194 searches → `results/` |
| 11 | `make_demo_queries.py` | Saves the 10 demo searches with model A's pass/fail |
| 12 | `make_catalogue.py` | Small product table for the app: class, title, shop image link |
| 13 | `loss.py` | The training goal: each photo must pick its own caption out of the batch (and vice versa) |
| 14 | `model.py` | Mini-CLIP: ResNet-50 (photos) + DistilBERT (captions), each mapped into one shared 256-d space |
| 15 | `dataset.py` | Feeds training: each photo with one of its captions (a different one each time), leaks removed |
| 16 | `train.py` | Training: photos + captions → loss → update, checks validation Recall@5 each epoch, keeps the best |
| *next* | Fine-tune CLIP (model C) | Week 5 |

**`apps/`:** `ui1_raw_clip.py` (plain CLIP demo, Week 3) · `ui2_finetuned_clip.py` (Week 6). Both only call `search_service.py`. Pictures load from the shops' own links, so no images are stored by us.

---

## 6. Tools used

| Tool | What for |
|------|----------|
| **CLIP** (open_clip, PyTorch) | The search model: images and text → vectors |
| **Qwen2.5-VL-7B** | An AI that looks at photos and labels them |
| **FAISS** | Fast lookup of the closest vectors |
| **Kaggle** | Free GPUs and private data storage |
| **Streamlit** | Simple web apps in Python |
| **pytest, Git, uv** | Testing, version control, Python setup |
