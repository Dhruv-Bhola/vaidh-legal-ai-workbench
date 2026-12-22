# Vaidh — Applied AI Legal Workbench
**Exploration Lab, IIT Kanpur • Applied AI Developer Internship Assignment**  
**Author:** Dhruv Bhola (`dharuvbhola@gmail.com`)

Vaidh is a local, client-isolated legal AI workbench built on Python 3.12 and Streamlit. It handles PDF/OCR ingestion with SHA-256 duplicate detection and version tracking, Sparse/Dense/Hybrid search over the 244-document (1M-word) legal library, mini GraphRAG, a trained passage reranker with ablation, dynamic claim verification, a fine-tuned 12-role legal meeting classifier (`distilbert-base-uncased` on Apple Silicon MPS), and dependability/latency benchmarks.

No paid APIs, cloud GPUs, or logins are required.

---

## Hardware & Software Environment
- **Hardware tested:** Apple Silicon MacBook (macOS `arm64`, MPS GPU acceleration)
- **Python:** 3.12 (`.venv`)
- **System dependency:** Tesseract OCR with English (`eng`) and Hindi (`hin`) language packs (`brew install tesseract tesseract-lang`)
- **Key Python libraries:** `streamlit`, `pandas`, `numpy`, `scikit-learn`, `rank_bm25`, `sentence-transformers` (`all-MiniLM-L6-v2`), `transformers`, `torch`, `networkx`, `pymupdf` (`fitz`), `pytesseract`

---

## Folder Structure
Place the supplied `data/` folder at the parent level (`../data/` relative to `vaidh_app/`):

```text
Applied_AI_Student_Pack/
├── data/                         # Supplied assignment dataset (unchanged)
└── vaidh_app/
    ├── app.py                    # Main 5-tab Streamlit UI (strict client isolation)
    ├── requirements.txt
    ├── README.md
    ├── Vaidh_Technical_Report.pdf
    ├── src/
    │   ├── ingest.py             # Task 1: Native/OCR extraction + SHA-256 duplicate check
    │   ├── ner.py                # Task 1: Regex NER with exact character offsets
    │   ├── chunker.py            # Task 1: 244 docs -> 5,966 passages with offsets
    │   ├── eval_task1.py         # Task 1: Synthetic OCR CER evaluation
    │   ├── search.py             # Task 2: BM25 + MiniLM Dense + Hybrid RRF indexes
    │   ├── eval_task2.py         # Task 2: Q01–Q10 Recall@5 & MRR@5 evaluation
    │   ├── graph_rag.py          # Task 2: 12-record NetworkX GraphRAG (OFF vs ON)
    │   ├── build_task3_pairs.py  # Task 3: 60 checked pairs (train-only, zero leakage)
    │   ├── train_reranker.py     # Task 3: Reranker training + ablation
    │   ├── task4_claims.py       # Task 4: Dynamic comparison + C01–C09 claim checks
    │   ├── train_meeting_model.py# Task 4: DistilBERT 12-role fine-tuning + minutes
    │   └── task5_benchmark.py    # Task 5: Latency/RAM benchmark + failure simulation
    └── artifacts/                # Generated JSON metrics, indexes & checkpoints
        ├── doc_registry.json
        ├── task1_metrics.json
        ├── task2_search_eval.json
        ├── task2_graph_eval.json
        ├── task3_pairs.jsonl
        ├── task3_eval.json
        ├── reranker_embed_only.pkl
        ├── reranker_embed_plus_lexical.pkl
        ├── task4_claims_eval.json
        ├── task4_meeting_eval.json
        ├── client_a_minutes.json
        ├── task5_benchmark.json
        └── meeting_classifier/   # Fine-tuned DistilBERT checkpoint + tokenizer
```

---

## Setup & Startup Commands
```bash
# 1. Create and activate virtual environment
cd vaidh_app
python3.12 -m venv .venv
source .venv/bin/activate

# 2. Install dependencies
pip install -r requirements.txt
pip install streamlit pandas

# 3. Launch the Streamlit app (loads precomputed artifacts/)
streamlit run app.py
```
Open `http://localhost:8501` in your browser.

---

> **Note on model checkpoints:** The fine-tuned DistilBERT checkpoint (`artifacts/meeting_classifier/`) is included inside the **Google Drive Code ZIP** (excluded from GitHub due to file-size limits). Reproducible training can be run directly with `python src/train_meeting_model.py` (~2–5 mins on Apple Silicon MPS).
## Reproducing All Scripts from Scratch (Optional)
All saved outputs and trained checkpoints are already included in `artifacts/`. To rerun everything from a fresh copy:

```bash
# Task 1: Ingestion, Chunking & OCR CER
python src/ingest.py
python src/chunker.py
python src/eval_task1.py

# Task 2: Indexes, Search Eval & Mini GraphRAG
python src/search.py          # ~36s on MPS to encode 5,966 passages
python src/eval_task2.py
python src/graph_rag.py

# Task 3: 60 Checked Pairs, Reranker & Ablation
python src/build_task3_pairs.py
python src/train_reranker.py

# Task 4: Claim Checks & 12-Role Meeting Classifier
python src/task4_claims.py
python src/train_meeting_model.py   # ~2–5 mins on Apple Silicon MPS

# Task 5: Latency/RAM Benchmark & Failure Simulation
python src/task5_benchmark.py
```

---

## Resetting the Demo
In the Streamlit sidebar:
- Set **Select Matter** back to `matter-a`.
- Set **Client A Reply Version** to `Original (v1 — 28 March)` or `Corrected (v2 — 30 March)`.
- Reload the page (`Cmd+R` / `F5`) to reset tab states.

---

## Summary of Key Results
- **Task 1 (OCR CER):** English scan `exact_cer = 0.0094` / `ws_norm_cer = 0.0`; Hindi scan `exact_cer = 0.0227` / `ws_norm_cer = 0.013` (negation `"NOT"` / `"नहीं"` preserved). Duplicate Hindi statute detected via identical SHA-256 (`99f550c8...52b74e`).
- **Task 2 (Search, 244 docs / 5,966 passages):** `Recall@5 = 1.0000` for all three methods; `MRR@5`: Sparse `0.8750`, Dense `0.8500`, Hybrid RRF `0.8750`. Mini GraphRAG (12 records, 63 nodes, 60 edges) stayed unchanged (`Recall@5 = 1.0000`, `MRR@5 = 0.5833` OFF vs ON).
- **Task 3 (Reranker, 60 pairs, 0 public-eval leakage):** Validation `MRR@5 = 0.875` for both `embed_only` and `embed_plus_lexical`. On public `Q01–Q10` (Hybrid top-20 pool), `hybrid` (`0.8750`) outperformed `embed_only` (`0.6667`) and `embed_plus_lexical` (`0.6083`) — reported honestly as a measured negative result.
- **Task 4 (Claims & Meeting Roles):** Dynamic comparison extracts `INR 80,000` vs `INR 480,000`; `C01–C09` claim checks achieved `Accuracy = 0.6667`, `FAR = 0.3333`. Fine-tuned `distilbert-base-uncased` improved `public_eval` **Macro-F1 from `0.0328` to `0.8241`** across 12 roles.
- **Task 5 (Dependability):** Caching BM25 + dense embeddings reduced mean query latency from **`2900.58 ms` to `127.85 ms` (95.59% speedup)** with **`65.55 MiB` peak RAM**. Simulated missing PDF (`FileNotFoundError`) handled gracefully.

---

## Known Limitations & Assumptions
1. **Task 1 Hindi OCR:** Legacy font encoding in `statute_contract_source_hi.pdf` produced garbled matras under native extraction, so `is_text_usable()` forces Tesseract OCR (`hin+eng`) for `lang == "hi"`. Minor character error observed on synthetic Hindi scan (`OCR-2026-004` read as `007₹-2026-004`).
2. **Task 3 Reranker:** With only 60 training pairs from 6 families, a linear `LogisticRegression` reranker did not beat RRF Hybrid ranking on public `Q01–Q10`.
3. **Task 4 Dynamic Date/Status Extraction:** Regex-based `extract_payment_fields()` captured exact amounts (`INR 80,000` / `INR 480,000`) but returned `unknown`/`missing` when phrasing omitted `"paid on"` / `"partially paid"`.
4. **AI Tools Disclosure:** Open-source libraries (`sentence-transformers`, `transformers`, `rank_bm25`, `networkx`, `streamlit`) and AI coding assistance were used for scaffolding, debugging, and documentation; all experiments were executed locally and results verified from generated `artifacts/`.