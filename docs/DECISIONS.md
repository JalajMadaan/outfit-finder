# Decision & Workflow Log — Shaadi & Festival Outfit Finder

A living record of **what** we built, **why** we chose it, and **how** we did it.
Updated after every step. Newest log entries at the top of each section.

How to read this:
- **Part 1 — Progress log:** a dated diary of what was done.
- **Part 2 — Decision records:** one entry per important choice (context → decision → alternatives → why → trade-offs → interview angle).
- **Part 3 — Infra & tooling:** every tool in the project, what it does, why it is here.
- **Part 4 — How-to:** the exact commands for recurring workflows.

Status values: `Accepted` (in use) · `Proposed` (agreed, not done yet) · `Superseded by D-xx` (replaced).

---

## Part 1 — Progress log

| Date | Week | What we did | Why / notes |
|------|------|-------------|-------------|
| 2026-12-25 | 4 | **Batch-size experiment done; Week 4 complete.** Batch 32 run (`outfit-finder-train-minclip` v4, ~30 min): val Recall@5 4.0% → 9.4% (best epoch 4) vs 9.7% for batch 128. Test (194 searches) P@5 **0.691 vs 0.718**, MRR 0.790 vs 0.798, NDCG@10 0.688 vs 0.699; largest drops on craft/occasion (0.425 vs 0.473) and Hinglish (0.673 vs 0.722); category equal (0.862). Per query: batch 128 better on 58, batch 32 on 39, 97 ties; paired bootstrap gap 0.027, 95% interval [0.000, 0.054] → direction as expected, small and borderline (one seed each). Train loss not comparable across batch sizes (log 32 vs log 128 starting points). Week 4 GPU ≈ 1.2 h | D-40 |
| 2026-12-25 | 4 | **Row B done.** Full run (`outfit-finder-train-minclip` v3): 5 epochs in 18 min on a T4 (0.65 s/step after epoch 1), loss 3.55 → 2.16, val Recall@5 (title captions) 3.6% → 6.97% → 8.96% → 9.33% → **9.65%** (still rising), scale 13.65 → 15.03; best = epoch 5. Kaggle index step failed (`faiss` not installed there) → built locally instead: `resize_images.py --split test` (7,500 images, 10 s) + `embed.py --model b` on the Mac's GPU (MPS, 47 s). **Model B on 194 searches: P@5 0.718 / MRR 0.798 / NDCG@10 0.699 / demo pass 66%** vs A 0.480 / 0.605 / 0.473 / 43%. Hinglish P@5 0.341 → 0.722. **Suspicion check:** 0 test ids and 0 leaked ids in training captions; 31/194 queries appear word-for-word as training captions, but B still wins on the other 163 (0.696 vs 0.470). Demo: B fixes 4 of A's 5 fails, breaks blue saree + printed palazzo. Out-of-domain: "a dog" → mojaris/jackets (B only knows this catalogue) | D-39 |
| 2026-12-25 | 4 | **Kaggle timing trial** (`outfit-finder-train-minclip` v2, 13 min; v1 failed in 1 min: notebook lacked a kernelspec). 5 × 100 steps, batch 128, T4: loss 4.47 → 2.50, val Recall@5 1.2% → 3.0% (random 0.07%), scale 14.3 → 13.9; 2.4 s/step in epoch 1 (cold disk reads) → 0.73 s/step once images are cached; validation 0.6 min. Full run estimate ≈ 25 min. **Found:** 70% of fixed val captions were generic templates ("a lehenga" shared by 203 photos) → Recall@5 mostly luck. **Fix:** val caption = the product title when present (86% of val photos); now 5,314 distinct val captions. `embed.py` can build model B's index (`type: minclip`, path overrides for Kaggle). Full run notebook: train + model B test index in one session | D-38 |
| 2026-12-25 | 4 | `src/train.py` (Claude wrote it at the user's request, explained with interview Q&A): AdamW with two learning rates (encoders 1e-5, new heads + scale 1e-3), weight decay 0.1, warmup 10% + cosine, fp16 autocast + GradScaler on GPU, drop_last, val text→image Recall@5 each epoch, keep best checkpoint, `history.csv`. `--smoke` laptop test: runs end to end (96 photos, 6 steps, 25 s; val R@5 0.05 = random, as expected). **Overfit-one-batch check:** loss 3.03 → 1.40 in 25 steps; floor ≈ 1.35–1.40 because 7 of the 16 captions were the identical "a photo of a saree" (false negatives). `tests/test_train.py` (schedule); 44 tests pass | D-37. Next: Kaggle timing trial, then full run |
| 2026-12-25 | 4 | `src/dataset.py`: `CaptionPairs` (train: random caption per load; val: one fixed caption per photo, seed 42), `TokenizeBatch` (pads to the longest caption in the batch), `load_captions` (drops leaks, refuses test ids, fails if images are missing unless smoke mode). `configs/minclip.yaml` data section. `tests/test_dataset.py` (5 tests; 43 total pass). Laptop smoke: 96 train photos / 480 captions; batch (16, 3, 224, 224) + tokens (16, 32); loss 2.90 vs log 16 = 2.77; forward + backward 2.1 s per 16 photos on CPU (→ GPU needed for 29k × epochs). Checked random caption choice: 5 captions ≈ 20% each over 1,000 loads | D-36. Next: train.py (user writes the loop) |
| 2026-12-25 | 4 | `src/model.py` (Mini-CLIP) + `configs/minclip.yaml` + `tests/test_model.py` (3 tests; 38 total pass). timm + transformers pinned. Params: ResNet-50 23.5 M, DistilBERT 66.4 M, projection heads 0.72 M, total 90.6 M. Real smoke test on 4 sample photos: vectors (4, 256), scale 14.29, untrained similarities ≈ 0, loss 1.359 ≈ log 4. DistilBERT splits "dhoti" into dh + ##ot + ##i. Load report lists unused masked-LM head weights (expected) | D-35. Next: data loading |
| 2026-12-25 | 4 | `src/loss.py`: symmetric contrastive (InfoNCE) loss (Claude wrote it at the user's request, explained line by line). `tests/test_loss.py` (5 tests: untrained → log B, perfect → ~0, wrong pairs > log B, symmetric, gradients reach the temperature too); 35 tests pass. Random 128-batch gives 5.16 vs log 128 = 4.85 (random vectors add a little noise) | Next: model.py |
| 2026-12-25 | 4 | Dataset terms discussed again. User wants a public repo and a public app that shows an image for every result, without images in GitHub. Plan offered (not yet done): the 608 products without shop links come from a **private Hugging Face dataset**, read by the app with a read-only token in Streamlit secrets; the rest keep the shop links; add a credit line; email the authors. Alternatives: private repo, remove the catalogue from history. **Postponed by user** to start Week 4 | Revisit at the end of Week 4 / HF setup in Week 5 |
| 2026-12-22 | 3 | **OPEN: dataset terms review.** IndoFashion access-form terms: research only, non-commercial, no third-party sharing, "should not be made publicly available in any case"; image copyright belongs to the shops. Public items to revisit: `indexes/catalogue_test.csv` (titles + image links), the public UI 1, `indexes/model_a.index`. Options discussed: private app, remove catalogue from repo/history, ask the authors, real photos only when run locally. Decision postponed to next session (user) | To decide before Week 4 work |
| 2026-12-22 | 3 | **UI 1 deployed** by the user on Streamlit Community Cloud: https://outfit-finder-ui1.streamlit.app (from `apps/ui1_raw_clip.py`, `apps/requirements.txt`, Python 3.11). Works: demo buttons, badges, shop images. Q from user: how do products with no image link get searched? → the photo file exists in the dataset (`images/test/3791.jpg`), only `image_url` is "N/A"; vectors were computed offline from the files, display is a separate concern. **Week 3 complete** (CLAUDE.md ticked, current week 4) | Next: Week 4 Mini-CLIP |
| 2026-12-22 | 3 | **UI 1 built** (`apps/ui1_raw_clip.py`): 10 demo buttons with pass/fail badges, free-text box, top-5 cards (image, class, score, ✅/❌ from labels, title, link to the original image). Thumbnails = shops' own image links (no images hosted by us), upgraded to 437×640 (Amazon) / 640 px (Flipkart); 608 products (8%, mostly sherwani 176 and lehenga 151) have "N/A" links → placeholder (7 of the 50 demo results). `src/make_catalogue.py` → `indexes/catalogue_test.csv` (committed); `search_service` now reads it. `indexes/model_a.index` committed (15 MB). `apps/requirements.txt` with CPU-only torch (resolves on Linux with 0 NVIDIA packages). Checked with Streamlit AppTest: 0 exceptions, badges match labels | D-34. User chose shop links + commit to GitHub |
| 2026-12-22 | 3 | **10 demo queries approved** (`configs/demo.yaml` → `src/make_demo_queries.py` → `data/demo_queries.json`). Pass (A): lehenga, men's kurta, dulhe ki sherwani, blue saree, printed palazzo. Fail (A): salwar, safed kurta gents, gulabi lehenga, men's mojari for wedding, shaadi ke liye laal saree. 6 women / 4 men, 5 English / 5 Hinglish, easy → hard. Script asserts 5/5 | D-33 |
| 2026-12-22 | 3 | **Row A done.** `src/evaluate.py` + `configs/evaluate.yaml`: 194 queries in ~3.5 s on CPU → `results/results.csv` + `results/per_query_a.csv` (scores, demo pass, top-5 ids). Model A: P@5 0.480, MRR@10 0.605, NDCG@10 0.473, demo pass 84/194. By type P@5: category 0.600, colour 0.508, craft/occasion 0.280, Hinglish 0.341. **ranx 0.6 cross-check identical** (throwaway venv, not in requirements). Zero at P@5: salwar, patiala salwar, palazzo, chunni, ethnic gown, saree petticoat, punjabi jutti for women; but "palazzo pants" 5/5 | D-32. Not suspiciously high (no leakage signal) |
| 2026-12-22 | 3 | `src/metrics.py` (Claude wrote it at the user's request): `hits_at_k`, `precision_at_k`, `recall_at_k`, `reciprocal_rank`, `ndcg_at_k` for one query (binary relevance). `tests/test_metrics.py`: hand-worked toy values, the NDCG `min(k, len(relevant))` ideal-list detail, and the capped-recall example (6 tests; 30 total pass) | ranx cross-check next, in evaluate step |
| 2026-12-22 | 3 | **Metric plan changed:** checked relevant counts per query (category 500; colour 21–169, median 57; craft/occasion 20–385, median 157) → Recall@5 capped at 1–25%, F1@5 ≈ 2·recall, both uninformative. Headline = Precision@5, MRR, NDCG@10 (+ Hinglish Precision@5). Recall@5 kept for one-answer tasks (epoch selection, Flickr8k); macro-F1 for 15-class classification. CLAUDE.md §5 + README updated | D-31 (user agreed) |
| 2026-12-22 | 3 | `src/search_service.py`: `search_text`, `search_texts` (batch, for evaluate.py), `search_image`; loads model + index + ids + product info once per model (`functools.cache`); paths resolved from the repo root so it runs from any folder. `tests/test_search_service.py` with a fake encoder (24 tests pass). Found: 3,751 empty cleaned titles load as NaN → filled with "" | D-30 |
| 2026-12-22 | 3 | Merged `docs/PROJECT_GOALS.md` into the **README** (problem, what we build, models, success criteria, results so far, roadmap, scope) and deleted it: the README is the front page, one fewer doc to keep in sync. Docs now: README (what/why) · ARCHITECTURE (how) · DECISIONS (detailed reasons) | User request |
| 2026-12-22 | 3 | Rewrote `docs/ARCHITECTURE.md` in plain language (core idea, 6-stage journey, models, where things run, folder map, tools). Added **`docs/PROJECT_GOALS.md`** (problem, what we build, success criteria as comparisons with the Week 3 baseline, learning goals, out of scope, deliverables). README lists the reading order: goals → architecture → decisions | Docs for presenting the project |
| 2026-12-22 | 3 | Added **`docs/ARCHITECTURE.md`** (big picture: one-picture idea, models A/B/C, pipeline diagram + step table, where things run, folder map, data, tech stack, evaluation, status; Mermaid diagrams render on GitHub). Moved `notebooks/kaggle_prepare_data.ipynb` → `kaggle/prepare_data/prepare_data.ipynb` so all GPU jobs live in `kaggle/`. README points to ARCHITECTURE first; CLAUDE.md asks to keep it in sync | Presentation: DECISIONS = why, ARCHITECTURE = what/how/where |
| 2026-12-22 | 3 | `src/embed.py`: model A FAISS index (7,500 × 512) from existing vectors; faiss-cpu 1.16.1; fixed macOS torch+faiss OpenMP crash (`tools/fix_macos_openmp.sh`); `tests/test_embed.py` (21 tests pass); first real searches work (~0.3 ms) | D-29 |
| 2026-12-19 | 2 | Created private Kaggle dataset **`jalajkumar007/outfit-finder-labels`** (attributes_test.csv, attributes_train.csv, captions.csv, test_queries.jsonl; ~16 MB) via `kaggle datasets create` — a separate small dataset instead of re-uploading the 1 GB images dataset. Hinglish queries kept as drafted (user OK). **Week 2 complete**: CLAUDE.md ticked (current week 3), README updated. Week 2 GPU ≈ 12 h | Week 3 notebooks attach both datasets |
| 2026-12-19 | 2 | **Train labelling done** (`outfit-finder-attributes-train` v1, commit `91afbdd`): 28,983 rows / unique ids, 1,017 leaks excluded, 28,211 s = **0.97 s/img** (+141 s load) ≈ **7.9 GPU h** (est. 7.5). Unknown: colour 0%, work 3%, occasion 0%, fabric 78%; 82 all-unknown rows. Train/test label distributions match (black 10/10%, embroidered 39/39%, wedding 21/21%). Saved as `data/attributes_train.csv`. **Captions rebuilt: 162,021** (train: template 57,966, title 24,866, vlm 28,901, hinglish 28,861; val: template + title). Most train products have 4–5 captions; no test or leaked ids. Minor harmless grammar quirks ("a … leggings and salwar") | Week 2 GPU total ≈ 12 h. Next: upload labels + captions to Kaggle, finish Week 2 |
| 2026-12-19 | 2 | Step 7 (part 2): attribute queries (45 colour + 48 work/occasion) and 41 Hinglish queries → **194 test queries**. Hinglish caption templates + gender rule in `captions.py` (18 tests pass); captions get Hinglish rows once train labels exist | D-28. Waiting on: user review of Hinglish queries; train labelling run |
| 2026-12-19 | 2 | Step 7 (part 1): 60 category test queries → `data/test_queries.jsonl` (500 relevant each). Flagged: Recall@5 capped at 1% with 500 relevant → metric choice in Week 3 | D-27. Next: Hinglish (method to decide) |
| 2026-12-19 | 2 | Step 6 (part 1): `src/captions.py`, `configs/captions.yaml`, `tests/test_captions.py` (16 tests pass). 104,259 captions for 36,483 train+val products; 2,137 contradicting titles dropped; no test or leaked ids in the file. Real `leaks.csv` (1,017) now in `data/` | D-26. Attribute captions added after train labelling finishes |
| 2026-12-19 | 2 | **Decided to label train with Qwen** (option A). Train titles have a colour word only 46% of the time, decoration 36%, occasion 8% → attribute captions add the words shoppers search with. Added `--exclude` (skip the 1,017 leaks). Started `kaggle/attributes_train`: 28,983 images, est. ~7.5 h, 10 h cap, commit `91afbdd` | Enables a Week 5 ablation: captions with vs without Qwen attributes |
| 2026-12-19 | 2 | **Attribute audit done** (Claude, blind, 50 stratified test images): colour 88%, work 88% (coarse groups), occasion 94% lenient; fabric dropped. Audit app kept in `tools/` for a later human colour check if wanted | D-25 |
| 2026-12-19 | 2 | **Test labelling done** (`outfit-finder-attributes-test` v1, commit `4a838f3`): 7,500 rows / 7,500 unique ids, 6,804 s = 0.91 s/img (+133 s load) ≈ **2 GPU h**. Unknown: colour 0%, work 3%, occasion 0%, fabric 79%; 17 rows all-unknown (parse failures). Colour spread looks healthy (black 787 … multicolour 595). Occasion follows class strongly (lehenga 94% wedding, sherwani 98% wedding, salwars/palazzos 97% casual) — plausible, but occasion is largely predictable from class. Rare values barely used: bandhani 4, mirror 11 → don't build queries on them. Fabric: leather for mojaris ✔, "georgette" for palazzos/salwars doubtful. Saved locally as `data/attributes.csv` (git-ignored); master copy = Kaggle run output (attach via `kernel_sources`) | Next: human audit (~50 images), captions (step 6), decide on labelling train (~29k × 0.91 s ≈ 7.3 GPU h) |
| 2026-12-19 | 2 | **Round 2 results** (7B, 100 val): prompt v2 @224 px 0.89 s/img — work unknown 39%→2%, occasion unknown 15%→0%, "festive" 13, "multicolour" 7; fabric unknown 37%→72% (honest: fabric not visible at 224 px). Original resolution: 1.04 s/img, 87–90% agreement with 224 px, no clear gain → **use 224 px**. Still missed: bandhani, 2 of 4 multi-colour packs. **Started test labelling**: `kaggle/attributes_test` (all 7,500 test, ~2 h, 4 h cap); script now appends after every batch, resumes, prints progress/ETA | D-23 accepted. Fabric too sparse for test queries; captions use fabric only when known |
| 2026-12-19 | 2 | Chose **Qwen2.5-VL-7B** (stay with plan; Qwen3-VL / APIs / Groq discussed, not adopted). Prompt v2 + synonyms + original-resolution option (D-23), 10 tests pass. Re-parsing trial 1 with synonyms: occasion unknown 31%→2% (3B), 15%→1% (7B). Round 2 pushed (version 2 of the trial notebook) | D-22 accepted, D-23 proposed |
| 2026-12-19 | 2 | **Qwen trial done** (7 min wall-clock, ~0.12 GPU h; transformers 5.20.2, torch 2.11, 2× T4). Speed: **3B 0.62 s/img, 7B 0.84 s/img** (+60 s / 147 s model load). 3B: rarely "unknown" but defaults to silk (45%) and plain (49%); 7B: honest "unknown" on fabric 37% / work 39%. Agreement 3B↔7B: colour 77%, fabric 50%, work 37%, occasion 65%. Eye check (16 images): 7B better on colour detail (navy vs 3B's orange, gold vs yellow) and decoration (zari, brocade); 3B better at "plain" for plain items; **both** pick one colour for multi-colour packs (should be multicolour) and missed bandhani. **Prompt bug:** both answer "festival" but list says "festive" → dropped as unknown. Also spotted label noise: a `petticoats` image showing camisoles | Next: fix prompt (festival synonym, multicolour rule, "plain" = no decoration), re-check 7B, then label test |
| 2026-12-19 | 2 | Step 5 started: `configs/attributes.yaml`, `src/attributes.py`, `tests/test_attributes.py` (8 tests pass), `kaggle/attributes_trial/`. Trial pushed & started via CLI (GPU T4 x2, 1 h cap) | D-22. Results pending |
| 2026-12-19 | 2 | Kaggle CLI set up (D-21). Verified `jalajkumar007/outfit-finder-prepared` (995 MB): embeddings present; **leaks.csv = 1,017 rows** ✔ (QuickGELU run). Kaggle **auto-unzipped** `images_224.zip` → images at `outputs/images_224/images_224/*.jpg` in the dataset | Future notebooks read images directly, no unzip. Dataset also contains the repo clone (`outfit-finder/`) — harmless clutter; avoid next time by cloning to `/kaggle/temp` |
| 2026-12-19 | 2 | Saved Kaggle version "notebook kaggle dedupe" (Save & Run All: **1 h 9 min on GPU T4**, expected ~25 min — most of it resize reading `/kaggle/input` with the GPU idle). Created private Kaggle dataset **`outfit-finder-prepared`** from its output: `images_224.zip` (843 MB), `products.csv` (7.15 MB), `leaks.csv` (28.9 kB), `dedupe_matches.csv` (860 kB), `embeddings/`. **Steps 1–4 of Week 2 done.** | Later notebooks attach this dataset instead of redoing resize/dedupe. Lessons: CPU-only steps without GPU; clone repo to `/kaggle/temp` so code isn't saved as output; time before estimating |
| 2026-12-17 | 2 | Dedupe rerun with QuickGELU (warning gone): > 0.95: 8,812 · > 0.97: 2,152 · > 0.98: 1,017 · > 0.99: 485. Viewed pairs per band → **threshold 0.98 final**, 1,017 leaks in `leaks.csv` | D-18 accepted. Counts roughly double per 0.01 step down = look-alikes being swept in, not more copies |
| 2026-12-17 | 2 | **First full Kaggle run** (GPU T4, ~25 min): products 2000/500/500 ✔, resize 45k ✔, dedupe 30k train × 7.5k test. Train images with a test match > 0.90: 26,730 · > 0.93: 19,005 · **> 0.95: 9,196 (31% of train!)** · > 0.97: 2,093 · > 0.98: 994 · > 0.99: 473. Log revealed (1) QuickGELU mismatch → fixed (D-20), dedupe to be rerun; (2) Kaggle is Python 3.13 (D-01 corrected). Lesson: resize is CPU-only but ran in a GPU session (~15 min idle GPU) → next time split CPU and GPU sessions | The plan's 0.95 would have thrown away 31% of training data. Final threshold after viewing pairs from the corrected model (D-18) |
| 2026-12-17 | 2 | Kaggle phone verified. Wrote `src/resize_images.py`, `src/dedupe.py`, `src/show_pairs.py`, `kaggle/prepare_data/prepare_data.ipynb` (moved from `notebooks/` on 2026-12-22); `--dataset-root` override instead of a second config. Local smoke test (`--limit 100`): resize 300 images < 1 s; dedupe on MPS ~30 s. **Flag: 0.95 threshold flagged 24/100 — pairs show only 0.985 was a true copy** | D-18 (threshold calibration), D-19 (resize) |
| 2026-12-16 | 2 | Title cleaning: `clean_title()` + `title_clean` column; `tests/test_clean_title.py` (4 tests, pass); pytest added. 3,751 empty cleaned titles (3,742 "N/A" + 9 junk/brand-only). Tests caught 2 bugs: glued codes deleting real words, "N/A" → "n a" | D-17. Some titles contradict labels (gown titled "kurti") → handle in captions step |
| 2026-12-16 | 2 | `src/prepare_data.py` → `data/products.csv`: 45,000 rows (train 2,000×15, val 500×15, test 500×15), ids unique. 3,742 missing titles (mostly sherwani, lehenga) | D-16. Week 2 order agreed: products → clean titles → resize → dedupe → Qwen attributes → captions (Qwen last: most GPU-expensive, don't run on images dedupe will drop) |
| 2026-12-15 | 1 | First commit `e329217` pushed to https://github.com/JalajMadaan/outfit-finder (public). **Week 1 complete** | Kaggle clones from here; Streamlit deploys from here |
| 2026-12-15 | 1 | Pre-commit check found 50 dataset images embedded in notebook outputs → installed `nbstripout` git filter; `data/sample/` git-ignored; added `README.md` | D-15 |
| 2026-12-15 | 1 | Added top-k accuracy to the notebook: **top-1 44%, top-3 80%, top-5 84%** | Big jump top-1 → top-3: CLIP usually has the right class in its top 3 but ranks it 2nd/3rd → fine-tuning should mostly fix ranking. The 8 images still missing at top-5 = garments CLIP really doesn't know |
| 2026-12-15 | 1 | **Zero-shot on 50 IndoFashion val images: 22/50 = 44%** (chance = 1/15 ≈ 7%). Worst: blouse, palazzo, petticoat 0%. Best: men mojari 100%. "dhoti pants" is a sink class — wrongly predicted 8 times (palazzos, petticoats, salwars, blouse); "women kurta" wrongly predicted 6 times | Baseline hypotheses for fine-tuning: CLIP doesn't know Indian garment names (petticoat, palazzo, dhoti) and over-uses a few prompts. Small sample: 1 image = 2% |
| 2026-12-15 | 1 | Removed Myntra samples. Added `configs/data.yaml` (dataset path, sample settings, label → readable name) and `src/make_sample.py` (50 class-balanced val images → `data/sample/`, images git-ignored, `sample.csv` kept). Notebook now reads `sample.csv`, shows true vs predicted, accuracy, per-class accuracy, mistakes table | D-14: same dataset everywhere; config instead of hard-coded paths |
| 2026-12-15 | 1 | IndoFashion access form filled; full dataset downloaded from Kaggle to `~/Downloads/indofashion_dataset/` (3.0 GB, outside the repo). Inspected: `images/{train,val,test}/N.jpeg` + `{split}_data.json` (JSON Lines). Counts 91,166 / 7,500 / 7,500 ✔. Val/test 500 per class ✔. **Train imbalanced: 2,546–11,694 per class.** Labels are snake_case (`kurta_men`, `gowns`, `dupattas`). Image size median ~220×320, min width 85. Titles contain product codes (e.g. `UFO301119SOLD_KHDI_1_Grey`) | Train imbalance → our 2,000/class subset balances it. Labels need a mapping to readable names for prompts. Titles need cleaning (data rule 3) |
| 2026-12-15 | 1 | Decided: IndoFashion everywhere, Myntra dropped; local tests use ~50 val images | D-14 |
| 2026-12-15 | 1 | First zero-shot run on 7 samples: 5/7 correct. Wrong: lehenga → gown (59%), salwar → dhoti pants (33%). Notebook now shows one image + top-5 bar chart per figure | Confusions are between visually similar Indian garments — exactly what fine-tuning should fix |
| 2026-12-15 | 1 | Downloaded 7 sample images (saree, kurta, kurti, dupatta, lehenga, salwar, nehru jacket) from HF `ashraq/fashion-product-images-small` via the datasets-server API into `notebooks/samples/` | Quick test images. **Found: every image in that dataset is 60×80 px** → open question D-13 |
| 2026-12-15 | 1 | Created `notebooks/01_zero_shot.ipynb`; tested on a dummy image: text `(15, 512)`, image `(1, 512)`, temperature 100, probs sum to 1 | First hands-on zero-shot classification; real photos go in `notebooks/samples/` (git-ignored) |
| 2026-12-15 | 1 | Clarified the three models and why ViT-B/32 | See D-04 (expanded) |
| 2026-12-15 | 1 | `git init` (branch `main`), local only, not pushed yet | Checked `.venv` is ignored by git |
| 2026-12-15 | 1 | Smoke test: loaded CLIP ViT-B/32, encoded 2 texts → shape `(2, 512)` | Proves torch + open_clip + weights work on the Mac |
| 2026-12-15 | 1 | Added `.gitignore` and pinned `requirements.txt` (Week 1 libraries only) | See D-11 |
| 2026-12-15 | 1 | Installed uv 0.13.15, Python 3.11.18, created `.venv` | D-01, D-02 now Accepted |
| 2026-12-05 | 1 | Created this decision log (`docs/DECISIONS.md`) | One place to explain every choice in interviews; avoids "why did we do this?" months later |
| 2026-12-05 | 1 | Checked local machine: Apple Silicon (arm64), Python 3.13 only, no brew/uv/conda | Need Python 3.11 to match the plan and Kaggle → see D-01, D-02 |
| 2026-12-05 | 1 | Agreed split: code + small tests in VS Code locally, GPU jobs on Kaggle | Mac has no CUDA GPU; see D-03 |

---

## Part 2 — Decision records

### D-01 · Python 3.11 — `Accepted`
- **Context:** Mac has Python 3.13. Plan fixes 3.11.
- **Decision:** Use Python 3.11 for the project, isolated in a virtual environment.
- **Alternatives:** Use 3.13 locally.
- **Why:** Same version as Kaggle → fewer "works on my machine" bugs. ML libraries (`faiss-cpu`, `open_clip_torch`, `torch`) are most battle-tested on 3.11.
- **Trade-offs:** Need a second Python installed (handled by uv, D-02).
- **Correction (2026-12-17):** The Kaggle log shows Kaggle now runs **Python 3.13**, not 3.11. Our code runs on both; we keep 3.11 locally and only install the libraries Kaggle lacks (`open-clip-torch`) instead of the full pinned `requirements.txt`. Revisit if a version difference ever causes a bug.
- **Interview angle:** *"How do you make local and cloud environments match?"* → pin the Python version and package versions (`requirements.txt`), use a virtual env, test the same commands in both places.

### D-02 · `uv` for Python versions, virtual env and packages — `Accepted`
- **Context:** No Python 3.11, no version manager installed.
- **Decision:** Install `uv` (by Astral) and use it to install Python 3.11, create `.venv`, and install packages.
- **Alternatives:** python.org installer + `venv` + `pip`; `pyenv`; conda.
- **Why:** One tool replaces three (pyenv + venv + pip), 10–100× faster installs, does not touch system Python. Widely adopted in industry.
- **Trade-offs:** Kaggle uses plain `pip`, so we keep a standard `requirements.txt` that works with both (`uv pip install -r` locally, `pip install -r` on Kaggle).
- **Interview angle:** *"What is a virtual environment and why use one?"* → a private set of packages per project so versions never clash between projects.

### D-03 · Local VS Code + Kaggle GPU workflow — `Accepted`
- **Context:** Mac (Apple Silicon) has no CUDA GPU. Fine-tuning CLIP on 30k+ images and running Qwen2.5-VL-7B need a GPU.
- **Decision:** Write and test on ~50 images locally on CPU → push to GitHub → `git clone` + run on Kaggle GPU → pull weights/indexes back.
- **Alternatives:** Train on Mac MPS (Apple GPU); paid cloud GPU; Colab.
- **Why:** Kaggle gives ~30 free GPU hours/week (T4/P100) and supports private datasets (needed for IndoFashion licence). Testing small locally first avoids wasting GPU hours on bugs. MPS is slow for this size and mixed precision (`torch.autocast`) is CUDA-first. Colab is the backup.
- **Trade-offs:** Two environments to keep in sync (see D-01, D-02). Code must take paths from config, not hard-code them.
- **Interview angle:** *"How did you train with no budget?"* → free Kaggle GPUs, smoke-tested locally on a tiny subset, checkpointed every epoch.

### D-04 · CLIP library: `open_clip_torch`, ViT-B/32, OpenAI weights — `Accepted` (from plan)
- **Decision:** `open_clip.create_model_and_transforms("ViT-B-32", pretrained="openai")`.
- **Naming:** `open_clip` = the *library* (code). `pretrained="openai"` = OpenAI's *weights* (trained on 400M image–text pairs). ViT = Vision Transformer (CLIP's image encoder); B = Base size; /32 = 32×32-px patches.
- **Alternatives (library):** OpenAI's original `clip` package; Hugging Face `transformers` CLIPModel.
- **Alternatives (model):** ViT-B/16 or ViT-L/14 (more accurate, 2–4× slower, L/14 ≈ 1.7 GB); LAION-trained OpenCLIP weights; SigLIP.
- **Why:** open_clip is maintained, supports fine-tuning cleanly, gives the matching image preprocessing in one call. ViT-B/32 (~150M params, ~600 MB) is the smallest standard CLIP → batch 128 fits a free T4, text encoder runs on CPU within the 2.7 GB Streamlit limit, and it is the most widely known baseline.
- **Model roles:** A = this model as-is (baseline). B = Mini-CLIP, learning only — expected to be much worse (30k pairs vs 400M). C = A fine-tuned = final model.
- **Interview angle:** *"What does /32 mean?"* → the image is cut into 32×32-pixel patches; 224/32 = 7 → 49 patch tokens. Bigger patches = fewer tokens = faster, slightly less detailed.

### D-05 · Fine-tuning with the same contrastive loss as pretraining (FLYP style) — `Accepted` (from plan)
- **Decision:** Symmetric InfoNCE, AdamW lr 1e-5, weight decay 0.1, cosine schedule + warmup, batch 128, 5 epochs, mixed precision. Keep the epoch with best validation Recall@5.
- **Alternatives:** Freeze CLIP and train a classifier head; cross-entropy on 15 classes.
- **Why:** Search is a text↔image task, so we train with the text↔image objective. Using the pretraining loss keeps the embedding space consistent and reduces forgetting. Small lr because the model is already good — we nudge, not retrain.
- **Interview angle:** *"Why such a small learning rate?"* → large updates destroy pretrained knowledge (catastrophic forgetting); we measure this with the Flickr8k check.

### D-06 · Mini-CLIP from scratch (ResNet-50 + DistilBERT) — `Accepted` (from plan)
- **Why:** Learning exercise — build both encoders + projection heads + learnable temperature to understand CLIP's internals, then compare against the real thing (row B).

### D-07 · FAISS `IndexFlatIP` with L2-normalised vectors — `Accepted` (from plan)
- **Why:** For unit-length vectors, inner product = cosine similarity. "Flat" = exact brute-force search; 7,500 items is tiny, so exact is fast enough and gives a clean baseline. HNSW (approximate) compared in Week 6.
- **Interview angle:** *"When would you switch from Flat to HNSW/IVF?"* → millions of items, where exact search gets too slow; you trade a little recall for big speed.

### D-08 · Streamlit apps calling a `search_service.py` layer — `Accepted` (from plan)
- **Decision:** Two Streamlit apps (UI 1 raw CLIP, UI 2 fine-tuned), hosted free on Streamlit Community Cloud.
- **Alternatives:** Gradio (similar, popular for ML demos, hosted on HF Spaces); FastAPI backend + React frontend (real-product style).
- **Why:** Pure Python, no HTML/JS to learn, has tabs/buttons/image grids/file upload built in, free hosting straight from GitHub. React + FastAPI would be weeks of non-ML work. The UI never touches FAISS or models directly — it calls `search_text` / `search_image`, like a frontend calling a search API, so the UI could later be swapped for FastAPI + React without changing the search code.
- **Trade-offs:** Streamlit reruns the whole script on every click → heavy things (model, index) must be loaded once with `@st.cache_resource`. Free tier has ~2.7 GB RAM → only the text encoder + precomputed image vectors are loaded.
- **Interview angle:** *"How would you take this to production?"* → `search_service.py` becomes a FastAPI endpoint, index moves to a vector DB or sharded FAISS, image embeddings computed offline in a batch job.

### D-09 · Hugging Face Hub for model weights; never in git — `Accepted` (from plan)
- **Why:** Git is bad at large binary files; HF Hub is built for model versioning and the Streamlit app can download weights at startup.

### D-10 · Data rules: no leakage, clean captions, licence-safe — `Accepted` (from plan)
- **Why:** Test images (or near-duplicates, CLIP sim > 0.95) in training would inflate scores and make the results meaningless. IndoFashion is research-only → images never in the public repo.

### D-11 · Pinned `requirements.txt`, libraries added only when needed — `Accepted`
- **Context:** Need the same library versions on the Mac and on Kaggle.
- **Decision:** One `requirements.txt` with exact versions (`torch==2.15.0`). Start with Week 1 libraries only; add new ones when a step needs them.
- **Alternatives:** Unpinned list; `pyproject.toml` + lock file (`uv lock`).
- **Why:** Pinned = reproducible: same code gives the same behaviour everywhere. Plain `requirements.txt` works with both `uv pip` (Mac) and `pip` (Kaggle). Adding libraries as we go keeps every dependency explainable.
- **Trade-offs:** Kaggle ships its own CUDA build of torch; reinstalling a different torch there wastes time. We will check this in the first Kaggle run and may skip torch there.
- **Interview angle:** *"Why pin versions?"* → an unpinned upgrade can silently change results or break code; pinning makes experiments reproducible.

### D-14 · One dataset everywhere: IndoFashion only — `Accepted`
- **Context:** Plan had IndoFashion (main) + Myntra (extra). Local smoke test used Myntra 60×80 images.
- **Decision:** Use IndoFashion for everything. Local testing = ~50 images from the **val** split (a few per class, git-ignored). Training = 30k from train. Best-epoch selection = val. Final scores + app catalogue = test, untouched until evaluation.
- **Alternatives:** Keep Myntra as extra training data (full-res or small).
- **Why:** Same image sizes, fields and classes locally and on Kaggle → no surprises; results comparable; simpler story. Removes the 60×80 problem (D-13).
- **Trade-offs:** Less training variety than IndoFashion + Myntra. Can revisit as an experiment later if model C underperforms.
- **Data source:** Kaggle mirror (attaches directly to Kaggle notebooks), plus the authors' access form for licence.
- **Interview angle:** *"Why develop on val, not test?"* → looking at test while building leaks information into your choices; the final number becomes optimistic.

### D-13 · Extra Myntra data is only 60×80 px — `Superseded by D-14` (Myntra dropped)
- **Context:** `ashraq/fashion-product-images-small` (in the plan as extra training data) has 60×80 images. CLIP trains at 224×224 → images would be upscaled ~3× and blurry.
- **Options:** (a) use the full-res version on Kaggle, `paramaggarwal/fashion-product-images-dataset` (~25 GB); (b) keep the small one but down-weight it; (c) drop it and use IndoFashion only.
- **Why it matters:** training on blurry images can teach the model low-detail features and hurt fine-grained cues (embroidery, zari work).
- **Interview angle:** *"How did you check data quality?"* → inspected image sizes before training and caught a resolution mismatch.

### D-15 · Strip notebook outputs before commit (`nbstripout`) — `Accepted`
- **Context:** The zero-shot notebook saved 50 IndoFashion photos inside its outputs (3.8 MB). `.gitignore` can't catch images embedded inside an allowed `.ipynb` file → would leak research-only images to GitHub.
- **Decision:** `nbstripout --install` registers a git filter (`.gitattributes`): git stores notebooks without outputs; the local file keeps them.
- **Alternatives:** Manually "Clear All Outputs" before each commit (easy to forget); don't commit notebooks.
- **Why:** Automatic → can't forget. Also keeps diffs small and readable. Verified: stored notebook 3.8 MB → 6.7 KB, 0 images.
- **Update (2026-12-19):** also strip `metadata.kernelspec` and `metadata.language_info.version` (`git config filter.nbstripout.extrakeys ...`): VS Code rewrites the kernel name when a kernel is picked, which showed up as a fake change. This setting lives in `.git/config` (local); on a new clone re-run `nbstripout --install` and the `extrakeys` command.
- **Also:** `data/sample/` is git-ignored entirely (titles are dataset content; the sample is rebuilt deterministically by `src/make_sample.py`, seed 42).
- **Interview angle:** *"How did you keep licensed data out of a public repo?"* → `.gitignore` for files, nbstripout for notebook outputs, data path outside the repo, dry-run `git add` before the first commit.

### D-16 · `products.csv` = single source of truth; dataset-derived tables stay out of git — `Accepted`
- **Context:** Raw data is 3 JSON files, train imbalanced (2,546–11,694 per class).
- **Decision:** `src/prepare_data.py` builds `data/products.csv` (`id, path, split, class, title, brand`): train balanced to 2,000/class (seed 42) + all val + all test = 45,000 rows. Ids like `train_74810` (unique, split visible). `path` relative to `dataset_root` so the same csv works on Mac and Kaggle. `data/*.csv` git-ignored (titles/brands are dataset content); rebuilt in seconds by the script.
- **Alternatives:** Commit the csv (licence risk); each script reads the JSON itself (logic duplicated, risk of mismatched splits).
- **Why:** One table → every script agrees on ids, splits, labels. Deterministic rebuild → nothing to store.
- **Finding:** 3,742 products (8%) have **no title** (608 in test), concentrated in sherwani (1,110) and lehenga (926); 1,058 more have ≤2 words. → Title captions alone can't cover every image: templates (from class) + Qwen attributes must fill the gap. Our own files (e.g. `test_queries.jsonl`) can still be committed.
- **Interview angle:** *"How did you handle imbalanced classes?"* → balanced subsampling of train; val/test were already balanced so scores are fair.

### D-17 · Rule-based title cleaning (`clean_title`) — `Accepted`
- **Context:** Data rule 3. Titles mix useful words (colour, fabric, garment) with noise: HTML codes (`&amp;`), product codes (`VCK1293`, `_DSDC23`), sizes (`Free Size`, `38+margin`), pack counts, brand names, and the placeholder `"N/A"` (6,445 titles) / `"See Designs"`.
- **Decision:** In `src/prepare_data.py`: placeholders → empty; HTML decode; lowercase; remove brand (whole word, skip "Generic"); `&` → "and"; punctuation → space; **drop every word containing a digit**; remove filler (`free size`, `pack of`, `pairs`…). Raw `title` kept, new column `title_clean`.
- **Alternatives:** LLM rewriting of every title (slow, costs GPU, harder to test); keep raw titles (noise in captions).
- **Why:** Six short rules cover most noise, run in seconds, are unit-tested on real titles. Punctuation is split *before* dropping digit-words — a test caught that `Kurti(VCK1293_Blue` otherwise lost "kurti" and "blue".
- **Known limits:** brands not in the `brand` column stay (`sri sai's fashion`, `floojo`); fragments of codes without digits stay (`ge ss`). Accepted: CLIP learns little from rare words; templates + Qwen captions add clean signal.
- **Found for step 6 (rule 2):** some titles contradict their label — e.g. class `gowns` with title "Blue A-Line Cotton Striped Kurti for Women" or "Salwar Suit Set". Captions must be checked against the class before use.
- **Interview angle:** *"Why rules and not an LLM?"* → cheap, deterministic, testable; spend GPU only where rules can't help (attributes from pixels). *"How do you know the cleaner works?"* → pytest on real examples, plus before/after spot checks; the test caught a real bug.

### D-18 · Dedupe threshold calibrated by looking at pairs, not fixed at 0.95 — `Accepted`: **0.98**
- **Final check (full run, QuickGELU model, 12 random pairs per band):**
  - **0.99–1.00 (485 imgs):** 12/12 identical photos (two at 1.0000).
  - **0.98–0.99 (532):** 12/12 same product — 8 same photo/shot, 4 colour variants of one listing (same multi-pack photo, one item recoloured). Treated as leaks.
  - **0.97–0.98 (1,135):** mostly different products in the same seller template (different jutti designs, saree with/without ruffles); ~1–2 possible same products.
- **Result:** threshold 0.98 → **1,017 train images dropped (3.4%)**, ~28,983 left. Plan's 0.95 would have dropped 8,812 (29%).
- **Known grey zone:** a few same-product pairs sit in 0.97–0.98. Accepted: cost is tiny, and lowering to 0.97 would also drop ~1,100 mostly-legitimate images.
- **Context:** Data rule 1 said CLIP similarity > 0.95 = near-duplicate. Smoke test (100 train × 100 test sarees): 24/100 train images flagged. Viewing the pairs: only the 0.985 pair was the same photo; 0.95–0.972 pairs were **different sarees** (different colours) in the same seller photo template (same model, pose, white background).
- **Decision:** Save every train image's closest test match (`data/dedupe_matches.csv`); view sample pairs per band with `src/show_pairs.py`; set the threshold at the lowest band where pairs are true copies. Provisional: 0.98 (config value).
- **Alternatives:** Keep 0.95 (would drop many legitimate products → less training data, no leakage gain); add a perceptual-hash pixel check (extra dependency; maybe later if bands are ambiguous).
- **Why:** A threshold is a property of the model + data, so it must be measured on this data. Catalogue photos make CLIP image-image similarity high even for different products.
- **Interview angle:** *"How did you choose the dedupe threshold?"* → saved all nearest-neighbour scores, looked at pairs per similarity band, picked where pairs became true copies. *"What's the cost of setting it too low / too high?"* → too low: throw away good training data; too high: leaks remain and the test score is inflated.

### D-19 · Resize once to short side 224, store as one zip on Kaggle — `Accepted`
- **Decision:** `src/resize_images.py`: keep aspect ratio, short side = 224, no crop, JPEG q90, file `{id}.jpg`; resumable (skips existing files). On Kaggle the 45k files are zipped into `images_224.zip` and saved as a private Kaggle dataset with `products.csv`, dedupe outputs and model A embeddings.
- **Why:** Every later step reads small files → faster. No crop → training can still use random crops. One zip is faster to save/attach than 45k files.
- **Interview angle:** *"Why not resize to exactly 224×224?"* → squashing distorts garments; cropping now loses information we might want for augmentation. CLIP's own preprocess does the final centre crop.

### D-20 · Load OpenAI CLIP as `ViT-B-32-quickgelu` — `Accepted` (corrects D-04)
- **Context:** The Kaggle log showed `UserWarning: QuickGELU mismatch ... pretrained tag 'openai' (quick_gelu=True)`. OpenAI trained CLIP with the QuickGELU activation; `"ViT-B-32"` in open_clip uses standard GELU, so the weights ran in a slightly different network. Missed earlier because local runs filtered warnings.
- **Decision:** Model name `ViT-B-32-quickgelu` (+ `pretrained: openai`), stored once in `configs/data.yaml → clip`, read by every script and the notebook.
- **Measured (50 val images):** GELU top-1/3/5 = 44/80/84% → QuickGELU 46/78/82%. Within noise at n=50, but QuickGELU is the correct model; all embeddings (dedupe, Week 3 FAISS) are recomputed with it.
- **Lesson:** read warnings, never filter them blindly.
- **Interview angle:** *"Did you use the pretrained model correctly?"* → the activation must match training; a silent mismatch gives plausible but wrong embeddings — a classic bug that only a warning reveals.

### D-21 · Kaggle CLI with an API token in `.env` — `Accepted`
- **Context:** Checking Kaggle runs and outputs through the web UI meant many screenshots and menu hunting.
- **Decision:** Official `kaggle` CLI (2.2.5) in `.venv`. New-style API token (Settings → API Tokens → Generate New Token) stored as `KAGGLE_API_TOKEN=...` in project `.env` (git-ignored, `chmod 600`). Load before use: `set -a && source .env && set +a`.
- **Alternatives:** `~/.kaggle/access_token` or legacy `kaggle.json` (legacy key: one per account, re-creating expires the old one); keep using the web UI.
- **Why:** Claude can check run status, list/download dataset files and push notebooks directly → faster loop, fewer manual steps. `.env` keeps all project secrets (Kaggle now, Hugging Face in Week 5) in one ignored file.
- **Security notes:** A first token was pasted in chat → revoked. The current token was also shared in chat → **rotate it when the project ends or if the chat is shared**. Never print the token in commands or logs.
- **Gotcha:** `kaggle==2.2.5` imports `six` without declaring it → `pip install six`.
- **Interview angle:** *"How do you manage secrets?"* → `.env` / secret manager, outside git, least-privilege file permissions, rotate on any exposure.

### D-23 · Attribute prompt v2: rules + synonyms; test 224 px vs original resolution — `Accepted`: **prompt v2 at 224 px**
- **Context:** Trial 1 eye check (D-22): "festival" ≠ "festive" dropped most occasion labels; one colour picked for multi-colour packs; colour sometimes taken from other clothes; 7B said "unknown" for plain items; bandhani/zari missed.
- **Decision:** Prompt v2 adds rules (label the garment only; several colours → multicolour; plain = no visible decoration; short definitions of zari, bandhani, block print and each occasion; fabric only if visible). A `synonyms` map in the config normalises near-misses (festival→festive, multi-color→multicolour, golden→gold…) before checking the lists; a test checks every synonym points to a real choice. `--dataset-root` lets the script read original-resolution images.
- **Effect already measured (no rerun):** re-parsing trial-1 answers with synonyms: occasion unknown 31% → 2% (3B), 15% → 1% (7B).
- **Round 2:** 7B + prompt v2 at 224 px vs original resolution, same 100 val images.
- **Alternatives considered (user chose to stay with the plan):** Qwen3-VL-8B (newer, same size); paid APIs (Claude Haiku 5.5); Groq `qwen3.8-27b` (preview, ~100 requests/day — too slow for bulk, possible free auditor).
- **Interview angle:** *"How did you improve the labels?"* → error analysis on a small sample → targeted prompt rules + output normalisation → re-measure on the same sample. Changing one thing at a time makes the effect attributable.

### D-22 · Qwen2.5-VL attributes with fixed choice lists; 3B vs 7B trial on val first — `Accepted`: **7B** (better colour/decoration detail; 0.84 vs 0.62 s/img)
- **Context:** Titles are missing for 3,742 products and rarely mention fabric/occasion. Colour/occasion test queries can't be scored without per-image labels.
- **Decision:** `src/attributes.py` asks Qwen2.5-VL for `colour, fabric, work, occasion` as JSON, choosing from fixed lists in `configs/attributes.yaml`; anything else → `unknown`. Prompt names the true garment class (keeps answers consistent with the label, data rule 2). Greedy decoding (repeatable), batch 8, float16 (T4 has no bfloat16). Trial: 3B and 7B on the same 100 class-balanced **val** images (not test — D-14), timed; then label test with the chosen model.
- **Alternatives:** Free-text descriptions (rich but inconsistent, hard to turn into labels); hand-labelling (days of work); CLIP zero-shot attributes (cheap, but CLIP is the model we're evaluating — circular).
- **Why:** Fixed lists give clean, countable labels for both captions and query relevance. Trial-first avoids committing hours of GPU to an unmeasured model.
- **Engineering:** job pushed from the laptop with `kaggle kernels push --accelerator NvidiaTeslaT4 -t 3600` (hard 1 h cap); code cloned to `/kaggle/temp` so only results are saved; parser unit-tested on messy answers (extra words, wrong case, invented values, cut-off JSON).
- **Interview angle:** *"Why trust VLM labels?"* → constrained outputs, unknown allowed, measured agreement between two models, spot-check by eye; report the error rate rather than assume it's zero. *"Why not label with CLIP?"* → circular: you'd be grading CLIP with CLIP's own guesses.

### D-25 · Drop Qwen fabric; coarse work groups for queries; audit done by Claude (blind) — `Accepted`
- **Context:** The user can't judge fabric/craft/occasion reliably (needs textile knowledge), and fabric isn't visible at 224 px (Qwen: 79% unknown).
- **Decisions:**
  1. **Fabric:** ignore Qwen's fabric labels. Fabric comes only from seller titles when they mention it.
  2. **Audit judge:** Claude labelled the same 50 test images **blind** (labels written before Qwen's answers were loaded), with a primary answer + acceptable alternatives for ambiguous images. Saved in `data/audit_labels_claude.csv`, comparison in `data/audit_result.csv`.
  3. **Work for queries:** use coarse groups — plain / printed (incl. block print, bandhani) / embroidered (incl. mirror) / zari-woven / sequin.
- **Results (Qwen vs Claude, n=50, ±≈9% at 95%):**
  | attribute | strict | lenient |
  |---|---|---|
  | colour | 62% | **88%** |
  | work (fine) | 58% | 80% |
  | work (coarse groups) | 68% | **88%** |
  | occasion | 82% | **94%** |
- **Error patterns:** colour — multi-item packs still get one colour (#8, #41), near-shades (mustard/gold/yellow); one label-noise image (a yellow top with jeans in `dhoti_pants`: Qwen labelled the jeans blue). Work — block print vs printed (3), embroidered vs printed (2), bandhani missed. Occasion — few errors, mostly casual vs festive.
- **Caveats:** Claude is a stronger model, not human ground truth; one judge; n=50 → wide intervals. Big strict-vs-lenient gaps show the categories themselves are ambiguous.
- **Interview angle:** *"How good were the VLM labels?"* → ~88% colour, ~88% coarse work, ~94% occasion against a stronger blind judge on 50 stratified test images; fabric dropped because a 224 px photo can't show it; reported strict and lenient scores because the labels are subjective.

### D-24 · Blind human audit of Qwen labels on 50 test images — `Superseded by D-25` (user can't judge fabric/craft; Claude did the blind audit)
- **Context:** Qwen labels are silver labels; colour/occasion test queries will depend on them, so their accuracy must be measured, not assumed.
- **Decision:** `tools/audit_app.py` (local Streamlit) shows 50 class-balanced test images (fixed seed), one at a time; the human picks colour/fabric/work/occasion from the same lists, **without seeing Qwen's answers**. Saved after every image to `data/audit_labels.csv` (git-ignored, resumable). A comparison script then reports per-attribute accuracy and error examples.
- **Alternatives:** Show Qwen's answer and ask "correct? y/n" (faster, but anchoring bias inflates accuracy); audit with a stronger model only (still not human ground truth).
- **Why test images?** We audit the *labels* that will define test relevance, so the sample must come from test. This measures annotation quality; it does not tune any model.
- **Tooling:** Streamlit added (`streamlit==1.68.0`, needed for the Week 3 UIs anyway); app verified headless with `streamlit.testing.v1.AppTest`. Images stay on the laptop.
- **Interview angle:** *"How accurate are your VLM labels?"* → blind human audit on a stratified sample; per-attribute accuracy; avoided anchoring by hiding model answers.

### D-26 · Captions: templates + label-checked titles + attribute captions; train/val only — `Accepted`
- **Context:** Contrastive training needs (image, text) pairs. Titles are missing for 8% and often vague; some contradict the class label (data rule 2).
- **Decision:** `src/captions.py` + `configs/captions.yaml` → `data/captions.csv` (`id, split, caption, source`; git-ignored).
  - **template** (every product): "a photo of a {garment}", "a {garment}".
  - **title**: cleaned title, **dropped if it names another class's garment and none of its own** (per-class garment word lists, whole-word match).
  - **vlm**: "a {colour} {work} {garment} {occasion}" from Qwen labels, unknown parts skipped, fabric not used; filled once train labels exist.
  - Only **train (minus the 1,017 leaks) + val**; **test never gets captions**.
- **Result (before train attributes):** 36,483 products, 104,259 captions (2–3 per product). Label check dropped **2,137 titles (5.9%)** — mostly gowns 584 (titled "kurta/kurti"), leggings & salwars 537, dhoti pants 389 (titled "patiala salwar", "kurti").
- **Alternatives:** keep all titles (teaches wrong garment words); drop products with conflicting titles entirely (loses images — they still get correct template captions).
- **Why trust the class label over the title:** class labels were curated by the dataset authors; titles are seller marketing text.
- **Interview angle:** *"How did you make sure captions didn't contradict labels?"* → keyword-based conflict check with the class as source of truth; dropped 6% of titles; unit-tested on real examples. *"Why several captions per image?"* → more varied correct text per image; one sampled per epoch acts like text augmentation.

### D-27 · 60 category test queries, relevance from human class labels — `Accepted`
- **Decision:** `configs/queries.yaml` (4 phrasings × 15 classes, our own text) → `src/make_queries.py` → `data/test_queries.jsonl` (committed: our text + test ids only). Each line: `qid, query, type, lang, class, relevant`. Relevant = all 500 test images of the class.
- **Rules:** each query means exactly one class (gendered where needed: "kurta"/"jutti" alone are ambiguous); no colour words. "bridal lehenga" / "wedding sherwani" allowed because every lehenga/sherwani is still relevant.
- **Open issue for Week 3 (metrics):** with 500 relevant items, textbook Recall@5 = |relevant ∩ top5| / |relevant| is capped at 1% → report Precision@5 / hit-rate@5 for category queries; Recall@K is meaningful for queries with few relevant items.
- **Interview angle:** *"Why several phrasings per class?"* → tests understanding of the garment, not one keyword. *"Why can Recall@K mislead?"* → when relevant sets are large, it's capped by K/|relevant|.

### D-28 · Attribute + Hinglish test queries; template-based Hinglish captions — `Accepted` (Hinglish queries pending user review)
- **Attribute queries (English):** chosen by counting rules in `configs/queries.yaml` so the selection is repeatable: per class, top 3 colours (no multicolour/unknown), top 2 coarse work groups, top 2 occasions; each needs ≥ 15 relevant test images and must cover ≤ 80% of the class (otherwise it's a category query in disguise, e.g. "embroidered lehenga" 436/500). Relevance = class AND Qwen test label (silver, ~88–94% accurate, D-25). Result: 45 colour + 48 work/occasion queries.
- **Hinglish queries:** 41 drafted by Claude (18 category, 16 colour, 7 occasion — e.g. "dulhe ki sherwani", "neeli kurti", "shaadi ke liye laal saree"); relevance computed the same way; queries with < 10 relevant would be skipped (none were). `lang: hinglish` enables the Hinglish-only score.
- **Totals:** `data/test_queries.jsonl` = **194 queries** (en: 60 category, 45 colour, 48 craft_occasion; hinglish: 18, 16, 7); every query ≥ 20 relevant; unique qids and texts (a duplicate "gents kurta" was caught by the check).
- **Hinglish captions (training):** templates, not an LLM: "{occasion} {colour} {garment}" with Hindi word lists (laal, gulabi, neela…; shaadi ke liye, tyohar ke liye…) and a gender rule (neela kurta / neeli kurti). Free, deterministic, unit-tested; less varied than an LLM. Generated once train attributes exist.
- **Interview angle:** *"How did you build a test set without human relevance labels?"* → category relevance from human class labels; attribute relevance from audited VLM labels, reported separately; selection rules avoid queries that are trivially equal to category queries. *"Templates vs LLM for Hinglish?"* → templates are correct by construction and testable; trade-off is variety.

### D-29 · FAISS IndexFlatIP per model; reuse model A vectors; macOS OpenMP fix — `Accepted`
- **Decision:** `src/embed.py` + `configs/embed.yaml`: images → L2-normalised vectors → `faiss.IndexFlatIP` → `indexes/model_{name}.index` + `model_{name}_ids.json` (row i ↔ product id; git-ignored). Model A's index built from the vectors already computed in the QuickGELU dedupe run (no GPU). Shared helpers (`ImageFiles`, `pick_device`, `load_clip`, `embed_images`) moved from `dedupe.py` into `embed.py`.
- **Why Flat (exact):** 7,500 × 512 is tiny; a search takes ~0.2–0.7 ms. Exact search is the ground truth to compare approximate indexes (HNSW) against in Week 6.
- **macOS crash:** torch and faiss-cpu pip wheels each bundle `libomp.dylib`; loading both → `OMP: Error #15` abort. `KMP_DUPLICATE_LIB_OK=TRUE` → segfault; faiss-cpu 1.9/1.11/1.13 all crash. **Fix:** `tools/fix_macos_openmp.sh` symlinks faiss's libomp to torch's (one runtime). Verified: faiss top-10 identical to numpy brute force on 200 random queries (max score diff 2e-7). Linux (Kaggle, Streamlit Cloud) unaffected. Re-run the script after reinstalling faiss or torch.
- **Checks:** `tests/test_embed.py` (self-match, scores = cosine, rejects unnormalised vectors); 21 tests pass. Smoke search: "lehenga", "men's kurta", "dulhe ki sherwani" → 5/5 correct class; "petticoat" 2/5.
- **Interview angle:** *"Why normalise before IndexFlatIP?"* → inner product of unit vectors = cosine. *"Flat vs ANN?"* → exact and simple at 7.5k; ANN (HNSW/IVF) trades a little recall for big speed at millions. *"Hardest bug?"* → duplicate OpenMP runtimes between two native libraries; diagnosed by isolating imports, fixed by sharing one runtime, verified against brute force.

### D-30 · `search_service.py` = the only way to search — `Accepted`
- **Decision:** One module with `search_text(query, model, k)`, `search_texts(queries, model, k)` and `search_image(img, model, k)`, each returning `[{id, score, class, title}]`, best first. A `Searcher` holds one model's index, ids, encoders and product table; `get_searcher(model)` builds it once per process (`functools.cache`; the Streamlit apps will add `@st.cache_resource`). Queries are L2-normalised before search, so the score is cosine.
- **Why:** UIs and `evaluate.py` never touch CLIP or FAISS, the way a website calls a search API. Swapping model A → C or Flat → HNSW changes one place. Loading CLIP takes seconds, while a search takes about 1 ms, so we load once.
- **Testability:** the encoders are passed into `Searcher` as functions, so tests use a 3-product fake index and a fake encoder (no model download).
- **Alternatives:** a REST API (FastAPI) in front of FAISS, which is more "real" but adds a server and hosting for no gain at this size; calling FAISS directly from the UI mixes the search logic into the page code.
- **Interview angle:** *"Why normalise the query too?"* → the catalogue vectors are unit length, and the query must be too, or the inner product is no longer cosine (it grows with the query's length; ranking for a single query is unchanged, but scores can't be compared across queries or thresholded). *"How would you scale this?"* → the same interface in front of an ANN index or a vector DB, with the encoder on a GPU server.

### D-31 · Precision@5 / MRR / NDCG@10 for search; Recall@5 only for one-answer tasks — `Accepted`
- **Context:** the plan listed Recall@5 as a main search metric. Recall@k = relevant found in top k ÷ all relevant. Our 194 queries have 20–500 relevant products each, so even a perfect top 5 scores 5/500 = 1% (category) and at most 25% (the smallest attribute query).
- **Decision:** on the test queries, report **Precision@5, MRR, NDCG@10** (overall, per type, Hinglish Precision@5). Keep `recall_at_k` in `metrics.py` for tasks with one right answer, where Recall@5 = "was it in the top 5?": validation epoch selection (caption → its own image) and the Flickr8k forgetting check. Use **macro-F1** (plus the confusion matrix) for 15-class garment classification.
- **Alternatives:** F1@5 (harmonic mean of P@5 and R@5; with recall tiny it is ≈ 2·recall, the same problem); "capped" recall = hits / min(k, |relevant|) (equals Precision@5 for every query we have, so it adds nothing); Recall@100 (measures something the shopper never sees).
- **Why:** pick metrics from what the user sees and from each metric's best possible value. The shopper sees 5 results; precision matches that, MRR rewards a correct first result, NDCG rewards good order.
- **Interview angle:** *"Why not recall?"* → it is capped by the number of relevant items; always check a metric's ceiling before comparing models. *"When is recall right?"* → when the relevant set is small (one-to-one retrieval like image↔caption), or in recall-oriented systems (first-stage candidate retrieval before a re-ranker, legal/patent search).

### D-32 · `evaluate.py`: top 10 per query, per-query file, ranx check outside requirements — `Accepted`
- **Decision:** fetch the top 10 per query (enough for P@5, MRR@10, NDCG@10), score with `metrics.py`, average overall / per type / Hinglish → `results/results.csv` (committed, goes in the README). Also save `results/per_query_{model}.csv` (scores, demo pass, top-5 ids) for picking demo queries and error analysis. MRR is cut at 10 (MRR@10): a first hit below rank 10 counts as 0, which is what a shopper would experience anyway.
- **ranx check:** ran once in a throwaway venv in the scratchpad (ranx pulls in numba, a heavy dependency not needed at runtime). P@5, MRR@10, NDCG@10 identical to ours on all 194 queries.
- **Why:** one script, the same for every model; a model is just a name in the config. Per-query rows make mistakes visible instead of hiding them in an average.
- **Interview angle:** *"How do you know your metric code is right?"* → hand-worked toy tests, then identical numbers to a standard library (ranx) on the real run. *"What did the baseline teach you?"* → CLIP knows common garment words but not Indian ones (salwar, chunni), is sensitive to wording (palazzo 0/5 vs palazzo pants 5/5), and is weakest on craft/occasion and Hinglish, which is what fine-tuning should fix.

### D-33 · Demo queries: paired, learnable fails, chosen from labels — `Accepted`
- **Decision:** 10 queries from the test set, easy → hard, 5 that model A passes and 5 it fails (pass rule computed from labels). Mix of women/men, English/Hinglish, garment/colour/craft/occasion. Fails are **paired** with passes so the cause is visible ("lehenga" passes, "gulabi lehenga" fails → the Hinglish colour word is the problem).
- **Fails must be learnable:** each fail's words appear in the training captions (salwar 6,574; safed + kurta 246; gulabi 2,410; mojari + wedding 681; shaadi + laal + saree 101). Dropped "mardana jutti" (0 training captions with "mardana", so fine-tuning cannot fix it) and "chunni" (59).
- **Expected limits (predictions to check in Week 5):** CLIP's English BPE tokenizer splits Hindi words into meaningless pieces ("laal" → la + al); ViT-B/32 sees 7 × 7 patches at 224 px, so fine details are hard; occasion is partly invisible and labelled by Qwen (~94% lenient); CLIP is weak at combining conditions (colour + occasion); gentle fine-tuning (lr 1e-5, 5 epochs) to limit forgetting.
- **Interview angle:** *"How did you choose demo queries without cherry-picking?"* → from the per-query results by a fixed pass rule, balanced by type/language/wear, and fails chosen to be fixable from the training data; predictions written down before training.

### D-34 · UI 1 hosting: shop image links, small committed catalogue + index, CPU-only torch — `Accepted`
- **Context:** Streamlit Cloud deploys from the public GitHub repo, but IndoFashion images can't go there (research-use licence), and `products.csv` / the index were git-ignored.
- **Decision (user's choice):** (1) **Thumbnails = the shops' own image links** from the IndoFashion JSON, shown straight from Amazon/Myntra/Flipkart; we host no images. Size codes upgraded for sharper pictures (Amazon `_UL320_` → `_UL640_`, Flipkart `/309/371/` → `/640/640/`). 200-link check: 92% load, 7% are "N/A" in the dataset, 1% dead → placeholder card. (2) **Commit** `indexes/catalogue_test.csv` (id, class, cleaned title, image link; 1.1 MB, text only) and `indexes/model_a.index` (15 MB); move to Hugging Face Hub in Week 5 with model C. (3) `apps/requirements.txt` (Streamlit Cloud reads the file next to the app first): runtime libraries only, with `torch==2.15.0+cpu` from the PyTorch CPU index.
- **Alternatives:** private Hugging Face copy of the 224 px thumbnails (every image shows, but we'd re-host images and need a token); index on HF Hub now (cleaner git history, more setup).
- **Trade-offs:** shop links can break over time; 8% placeholders, concentrated in sherwani/lehenga. Fix if needed: privately host just those 608.
- **Interview angle:** *"How did you deploy without shipping the dataset?"* → precomputed vectors + a text catalogue, images loaded from their original URLs. *"Why a separate requirements file?"* → the default Linux torch wheel pulls ~2.5 GB of CUDA libraries a free CPU server can't use.

### D-35 · Mini-CLIP design details — `Accepted`
- **Decision:** `MiniCLIP` = timm `resnet50` (ImageNet weights, classifier removed with `num_classes=0` → 2048-d) + Hugging Face `distilbert-base-uncased` (768-d), each followed by one `nn.Linear` projection head to 256-d, then L2-normalised. Caption summary = the **[CLS] token** (first position) of DistilBERT's last layer. Learnable scale stored as `log_scale` (init log(1/0.07)), used as `exp(log_scale).clamp(max=100)`. Each encoder gets its own preprocessing: timm's ResNet-50 transform (resize + centre crop + ImageNet normalisation) and DistilBERT's tokenizer (max 32 tokens). `pretrained=False` option builds random weights for fast tests.
- **Alternatives:** mean pooling over all tokens (often a bit better for sentence vectors; slightly more code); a 2-layer MLP projection head (more capacity, more to explain); freezing the encoders and training only the heads (faster, less accurate; may try as a comparison).
- **Why:** simplest version that is still a real CLIP: two towers, shared space, contrastive loss, learnable temperature. Matches the plan (CLAUDE.md §3).
- **Interview angle:** *"What is a projection head for?"* → the encoders speak different "languages" (2048-d image features, 768-d text features); the heads translate both into one shared space. *"Why [CLS]?"* → BERT-style models are trained to put a sentence summary there; simple and standard. *"Why does a hand-built CLIP lose to OpenAI CLIP?"* → its encoders were never trained together, and we have ~29k pairs vs CLIP's 400 M.

### D-36 · Training pairs: one random caption per photo per load; fixed caption for validation — `Accepted`
- **Decision:** a dataset item is a **photo** (not a caption row). Train: each time the photo is loaded, one of its 4–5 captions is picked at random. Val: one caption per photo chosen once (seed 42), so epoch-to-epoch scores are comparable. Leaked photos dropped and test ids rejected inside the loader (data rule 1, enforced in code, not only by the caption builder). Captions tokenised per batch, padded to the longest caption in that batch.
- **Alternatives:** one item per caption row (≈133k items/epoch; the same photo could appear twice in one batch, and a photo paired with two of its own captions would make one "negative" actually correct, confusing the loss); always use the same caption (less variety, overfits to one phrasing).
- **Why:** every photo once per epoch, no duplicate photos in a batch, and the model sees all phrasings (English template, title, Qwen attributes, Hinglish) over the epochs: free augmentation.
- **Interview angle:** *"What's a false negative in contrastive learning?"* → two items in the batch that actually match but are treated as wrong; one item per photo avoids the obvious case (same photo twice). Near-identical products in one batch can still cause it; with 15 classes this is real and is one reason fine-grained retrieval is hard.

### D-37 · Mini-CLIP training setup — `Accepted`
- **Decision:** AdamW, two parameter groups: pretrained encoders lr 1e-5, new projection heads + scale lr 1e-3; weight decay 0.1; linear warmup for 10% of steps, then cosine decay to 0; batch 128, 5 epochs; fp16 mixed precision (`torch.autocast` + `GradScaler`) on GPU; `drop_last=True`; validation = text→image Recall@5 on the 7,500 val photos with one fixed caption each; keep the best epoch's weights.
- **Why two learning rates:** the encoders already know images/English, so big steps would wreck that knowledge; the heads start random and must learn fast. **Warmup:** the random heads produce large, noisy gradients at the start; ramping the lr up avoids damaging the pretrained encoders in the first steps. **Cosine:** big steps early, fine adjustments at the end. **GradScaler:** in 16-bit, tiny gradients can round to 0; it multiplies the loss before backward and divides it back before the update.
- **Checks:** smoke run end to end; overfit one batch (loss must fall); the floor seen there is explained by identical captions (false negatives).
- **Alternatives:** freeze the encoders (train only heads; faster, weaker); one learning rate for everything (simpler, but either too slow for the heads or too harsh on the encoders).
- **Interview angle:** see the Q&A given in chat (two lrs, warmup, cosine, mixed precision, why validate with Recall@5, overfit-one-batch, false negatives).

### D-38 · Validation caption = the product title — `Accepted`
- **Context:** validation Recall@5 assumes each caption has exactly ONE right photo (its own). With a random fixed caption, 70% of val photos got a generic template ("a lehenga", "a photo of a sherwani"), each shared by ~100–200 val photos, so finding "its own" photo was luck. Found from the timing trial's low Recall@5 (3%) by checking which captions were used.
- **Decision:** the fixed val caption is the cleaned title when the product has one (6,427 of 7,500), otherwise a random caption. Distinct val captions: 5,314 (from a few dozen dominant templates).
- **Trade-off:** titles are the "shop wording", so validation measures specific-product matching, not Hinglish/attribute phrasing (val has no Qwen or Hinglish captions). The test queries (Precision@5 etc.) cover those.
- **Interview angle:** *"Your validation score looked low. What did you do?"* → checked the data before the model: the metric assumed one right answer but the captions had hundreds. Fix the measurement first, then judge the model.

### D-39 · Reading row B: a specialist beats a generalist on its own turf — `Accepted`
- **Result:** our hand-built Mini-CLIP (B) beats OpenAI CLIP (A) on the 194 test searches (P@5 0.718 vs 0.480), the opposite of the prediction in Week 4's plan.
- **Checked before believing it:** no test photo or near-copy (> 0.98) in training (asserted in the loader); 31 queries match a training caption word-for-word, but B also wins on the remaining 163 (0.696 vs 0.470), so it isn't memorising query strings.
- **Why it happens:** the test catalogue is the same domain as training (Indian shop photos, 15 garment types, short product-style text). B learned exactly these classes, our caption templates and our Hinglish patterns; CLIP never saw them ("salwar", "gulabi"). Domain match outweighs 400 M generic pairs here.
- **Honest caveats:** (1) colour/occasion relevance comes from the same Qwen labels B trained on (shared label bias, D-25), so part of B's colour/occasion gain may be learning Qwen's habits; (2) the Hinglish captions and Hinglish queries were built with the same word maps; (3) B knows nothing outside this catalogue ("a dog" → mojaris), whereas CLIP is general. The Week 5 forgetting check (Flickr8k) can show this for B too.
- **Interview angle:** *"Why did a 90 M-parameter model trained on 29k pairs beat CLIP?"* → in-domain specialist vs out-of-domain generalist; then list the checks done (leakage, unseen-query split) and the caveats (shared labels and templates, no general knowledge). Expectation for C: CLIP's general knowledge plus this domain knowledge.

### D-40 · Batch-size experiment: 128 beats 32, but only slightly — `Accepted`
- **Setup:** identical Mini-CLIP runs except batch size (128 vs 32): same data, seed, 5 epochs, learning rates, schedule. Batch 32 makes 4× more updates per epoch but each photo sees 31 negatives instead of 127.
- **Result:** batch 128 is a little better on the test searches (P@5 0.718 vs 0.691), mostly on the fine-grained types (craft/occasion −0.048, Hinglish −0.049, colour −0.043); garment category is unchanged. Paired bootstrap over the 194 queries: gap 0.027, 95% interval [0.000, 0.054]: consistent with "more negatives help", but borderline with one seed per setting.
- **Reading it:** more negatives matter most when the model must separate *similar* items (a red saree vs a maroon one), not different garment types, which matches where the drop shows up. The effect is small at this scale; CLIP's 32,768 batch matters for 400 M diverse pairs. Training loss can't be compared across batch sizes (a batch of 32 is an easier quiz: random-guess loss log 32 = 3.47 vs 4.85).
- **Not done (cost):** more seeds, batch 256 (T4 memory), lr scaled with batch size.
- **Interview angle:** *"Why do bigger batches help contrastive learning?"* → more negatives per step, a harder quiz, sharper distinctions between similar items. *"Did you prove it?"* → measured a small gain in the expected direction, gave the confidence interval, and said why it is borderline instead of overclaiming.

<!-- Template for new decisions:
### D-xx · Title — `Status`
- **Context:**
- **Decision:**
- **Alternatives:**
- **Why:**
- **Trade-offs:**
- **Interview angle:**
-->

---

## Part 3 — Infra & tooling

| Tool | What it does | Why we use it | Where it runs | Status |
|------|--------------|---------------|---------------|--------|
| VS Code | Editor, terminal, notebooks | Main workspace | Mac | In use |
| Python 3.11.18 | Language runtime | Match Kaggle (D-01) | Mac + Kaggle | Installed (`.venv`) |
| uv 0.13.15 | Python versions, venv, packages | One fast tool (D-02) | Mac | Installed |
| Git + GitHub | Version control, code transfer to Kaggle | Industry standard; Kaggle clones from it | Mac + Kaggle | In use: github.com/JalajMadaan/outfit-finder (public) |
| pytest 9.2.0 | Runs unit tests in `tests/` | Prove data/metric code works on known examples | Mac + Kaggle | Installed |
| nbstripout 0.9.2 | Git filter that strips notebook outputs | Keep embedded dataset images out of git (D-15) | Mac | Installed |
| faiss-cpu 1.16.1 | Vector search index (IndexFlatIP) | Fast nearest-neighbour search over product vectors (D-07, D-29) | Mac + Streamlit Cloud | Installed; macOS needs `tools/fix_macos_openmp.sh` |
| Streamlit 1.68.0 | Python → local web page | Label-audit tool now; project UIs in Week 3+ (D-08, D-24) | Mac (later Streamlit Cloud) | Installed |
| Kaggle CLI 2.2.5 | Talk to Kaggle from the terminal | Check runs, fetch outputs, push notebooks without the web UI (D-21) | Mac | Installed; token in `.env` |
| Kaggle Notebooks | Free GPU (T4/P100) | Training + bulk embedding (D-03) | Cloud | In use (user `jalajkumar007`, phone verified) |
| Hugging Face Hub | Stores model weights | Not in git (D-09) | Cloud | Pending account |
| Streamlit Community Cloud | Hosts the two apps | Free Python app hosting (D-08) | Cloud | In use: UI 1 at outfit-finder-ui1.streamlit.app (D-34) |
| timm 1.0.32 | Library of pretrained image models | ResNet-50 (ImageNet) image encoder for Mini-CLIP + its matching preprocessing (D-35) | Mac + Kaggle | Installed (came with open_clip; now pinned) |
| transformers 5.27.1 | Hugging Face library of pretrained text/vision models | DistilBERT text encoder + tokenizer for Mini-CLIP (D-35); Qwen labelling on Kaggle | Mac + Kaggle | Installed |
| Weights & Biases | Training charts | Optional tracking | Cloud | Optional |

### Datasets (links checked 2026-12-15)

| Dataset | Role | Link | Access |
|---------|------|------|--------|
| IndoFashion | **Main**: train (30k subset), val, test + search catalogue | Paper: https://arxiv.org/abs/2104.02830 · Repo: https://github.com/IndoFashion/IndoFashion · Form: https://docs.google.com/forms/d/10Nke6m8MvCxP7hoJQ_k-mtiejbXtE0RliX9w_8pooLQ | Official route = form → authors send a download script. Research use only |
| IndoFashion (Kaggle mirror) | Same data, already on Kaggle | https://www.kaggle.com/datasets/validmodel/indo-fashion-dataset | Third-party upload; same research-only terms apply |
| Myntra small | ~~Optional extra training~~ dropped (D-14) | https://huggingface.co/datasets/ashraq/fashion-product-images-small | Open, 60×80 px |
| Myntra full-res | ~~Possible replacement~~ dropped (D-14) | https://www.kaggle.com/datasets/paramaggarwal/fashion-product-images-dataset | Kaggle account, ~25 GB |
| Flickr8k | Forgetting check (Week 5) | https://www.kaggle.com/datasets/adityajn105/flickr8k | Kaggle account |

---

## Part 4 — How-to (filled in as we go)

### Local setup (one time, on a new machine)
```bash
curl -LsSf https://astral.sh/uv/install.sh | sh   # install uv, then reopen terminal
uv python install 3.11                            # get Python 3.11
uv venv --python 3.11 .venv                       # create the project's private env
source .venv/bin/activate                         # use it in this terminal
uv pip install -r requirements.txt                # install pinned libraries
```
Check: `python --version` → `3.11.x`.
In VS Code: Cmd+Shift+P → "Python: Select Interpreter" → `.venv`.

### Build the local 50-image sample
1. Set `dataset_root` in `configs/data.yaml` to where IndoFashion is unzipped.
2. `python src/make_sample.py --config configs/data.yaml` → `data/sample/images/*.jpeg` + `data/sample/sample.csv`.
3. Check: prints "copied 50 images" and 3–4 per class; `git status -uall data/` shows only `sample.csv`.

### Build products.csv
`python src/prepare_data.py --config configs/data.yaml` → `data/products.csv` (45,000 rows). Check: the printed table shows 2000 / 500 / 500 for every class.

### Build captions
`python src/captions.py --config configs/captions.yaml` → `data/captions.csv`. Needs `data/products.csv`, `data/leaks.csv`, and (optional) `data/attributes_train.csv`. Check: summary table per split/source, "titles dropped" count, no `test_` ids.

### Build a model's search index
```bash
bash tools/fix_macos_openmp.sh        # macOS only, once after installing faiss/torch
python src/embed.py --config configs/embed.yaml --model a \
    --vectors data/embeddings/model_a_test.npy --ids data/embeddings/model_a_test_ids.json
```
Check: prints `index: 7500 vectors x 512 dims`. Vectors come from `outfit-finder-prepared/outputs/embeddings/`.

### Search from the command line
```bash
python src/search_service.py --model a --query "pink saree"          # top 5
python src/search_service.py --model a --query "dulhe ki sherwani" --k 10
```
Check: prints rank, score, class, id and title. In code: `from search_service import search_text`.

### Score a model on the test queries
```bash
python src/evaluate.py --config configs/evaluate.yaml     # models listed in the config
```
Check: prints the summary table; writes `results/results.csv` and `results/per_query_<model>.csv`.

### Rebuild the demo queries
```bash
python src/make_demo_queries.py --config configs/demo.yaml   # edit the list in configs/demo.yaml
```
Check: prints PASS/fail per query and `5 pass, 5 fail`.

### Run UI 1 locally
```bash
python src/make_catalogue.py --config configs/embed.yaml   # only if the index or products change
streamlit run apps/ui1_raw_clip.py                         # opens http://localhost:8501
```
Check: click "lehenga" → ✅ PASS, 5 of 5 right; click "salwar" → ❌ FAIL.

### Build model B's index locally (after training on Kaggle)
```bash
kaggle kernels output jalajkumar007/outfit-finder-train-minclip -p <dir>   # minclip_best.pt -> checkpoints/
python src/resize_images.py --split test         # 7,500 test images at 224 px (local, git-ignored)
python src/embed.py --config configs/embed.yaml --model b
python src/evaluate.py                           # models listed in configs/evaluate.yaml
```

### Train Mini-CLIP
```bash
python src/train.py --config configs/minclip.yaml --smoke          # laptop: 1 epoch on local images
python src/train.py --config configs/minclip.yaml --image-dir <dir> --captions-csv <csv> --leaks-csv <csv>   # Kaggle GPU
```
Check: first loss ≈ log(batch size) (4.85 for 128) and falling; `history.csv` gets one row per epoch.

### Use the Kaggle CLI (laptop)
```bash
set -a && source .env && set +a                                  # load KAGGLE_API_TOKEN
kaggle datasets list --mine                                      # my datasets
kaggle datasets files jalajkumar007/outfit-finder-prepared       # files in a dataset
kaggle datasets download jalajkumar007/outfit-finder-prepared -f outputs/leaks.csv -p <dir>
kaggle kernels status jalajkumar007/<notebook-slug>              # is a run finished?
kaggle kernels output jalajkumar007/<notebook-slug> -p <dir>     # download a run's outputs
```

### Run tests
`pytest tests/ -v` (from the project root, with `.venv` active). All must pass before pushing.

### Add a new library
1. `uv pip install <lib>` 2. `uv pip freeze | grep <lib>` 3. add `<lib>==<version>  # why` to `requirements.txt` 4. add a row to the tooling table.

### Run on Kaggle (data prep)
1. Laptop: smoke-test with `--limit 100`, `pytest tests/`, `git push`.
2. Kaggle → Create → New Notebook → File → Import Notebook → `kaggle/prepare_data/prepare_data.ipynb` (moved from `notebooks/` on 2026-12-22) (or upload it).
3. Right panel: Add Input → `validmodel/indo-fashion-dataset`; Accelerator → GPU T4; Internet → On.
4. Run All. Look at the pair images and decide the threshold (D-18).
5. Save Version → Output tab → **New Dataset** (private), name `outfit-finder-prepared`.
6. **Stop the session** (top right power button) so GPU hours stop counting.

### Deploy an app
_To be added in Week 3._
