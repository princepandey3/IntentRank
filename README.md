# IntentRank — E-Commerce Semantic Search Engine

A production-architecture neural retrieval system built on the Amazon Product dataset.
Replaces keyword search with a **Bi-Encoder → FAISS → Cross-Encoder** two-stage pipeline,
evaluated with Mean Reciprocal Rank (MRR).

---

## Architecture

```
User Query
    │
    ▼
┌─────────────────────────────────────────────────┐
│  Stage 1 — Bi-Encoder + FAISS  (< 1 ms)         │
│  • Encode query → 384-dim dense vector           │
│  • FAISS IndexFlatL2 ANN search → top-50 docs   │
└─────────────────────────────────────────────────┘
    │  50 candidates
    ▼
┌─────────────────────────────────────────────────┐
│  Stage 2 — Cross-Encoder Re-ranking             │
│  • Score each (query, doc) pair jointly         │
│  • Sort by relevance logit → return top-10      │
└─────────────────────────────────────────────────┘
    │
    ▼
  Final ranked results
```

**Why two stages?**

| Model | Speed | Accuracy | Used for |
|---|---|---|---|
| Bi-Encoder (all-MiniLM-L6-v2) | ⚡ Fast (pre-computed) | Moderate | Candidate retrieval |
| Cross-Encoder (ms-marco-MiniLM-L-6-v2) | 🐌 Slower (per pair) | High | Precision re-ranking |

---

## Tech Stack

`Python` · `sentence-transformers` · `faiss-cpu` · `pandas` · `numpy` · `torch`

---

## Quick Start

```bash
# 1. Install dependencies
pip install -r requirements.txt

# 2. Build the FAISS index (run once)
python 1_build_index.py

# 3. Run the search engine demo
python 2_search_engine.py

# 4. Evaluate with MRR
python 3_evaluate_mrr.py
```

---

## File Structure

```
IntentRank/
├── requirements.txt        # Pinned dependencies
├── 1_build_index.py        # Offline: encode corpus → build FAISS index
├── 2_search_engine.py      # Online:  IntentRankEngine class (two-stage search)
├── 3_evaluate_mrr.py       # Eval:    MRR@10 over 5 annotated test queries
├── amazon_products.json    # Generated: mock 50-product catalogue
├── faiss.index             # Generated: serialised FAISS index
└── documents.json          # Generated: doc_id → metadata mapping
```

---

## Evaluation

Mean Reciprocal Rank (MRR@10) across five diverse query types:

| Query | Target | Expected Rank |
|---|---|---|
| Wireless headphones with noise cancellation | B001 | 1 |
| Beginner Python programming textbook | L005 | 1 |
| Adjustable weights for home strength training | S001 | 1 |
| Cold brew coffee maker | K002 | 1 |
| Lightweight jacket for cold weather hiking | C002 | 1 |

Expected MRR: **≥ 0.85** with the default model configuration.

---

## Scaling to 50 000+ Products

The mock dataset ships with 50 representative products.
To scale to the full Amazon catalogue:

1. Replace `amazon_products.json` with the real dataset.
2. Swap `IndexFlatL2` for `IndexIVFFlat` or `IndexHNSWFlat` in `1_build_index.py`
   for approximate (but faster) retrieval at 50K+ vectors.
3. Use GPU-accelerated `faiss-gpu` for index build speed.
