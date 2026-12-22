import json
import pickle
import re
from pathlib import Path
import numpy as np
from rank_bm25 import BM25Okapi
from sentence_transformers import SentenceTransformer

ARTIFACTS_DIR = Path(__file__).resolve().parents[1] / "artifacts"
PASSAGES_PATH = ARTIFACTS_DIR / "passages.jsonl"
BM25_CACHE = ARTIFACTS_DIR / "bm25_index.pkl"
DENSE_CACHE = ARTIFACTS_DIR / "dense_embeddings.npy"
MODEL_NAME = "all-MiniLM-L6-v2"


def tokenize(text: str) -> list[str]:
    return re.findall(r"\w+", text.lower())


def load_passages() -> list[dict]:
    passages = []
    with open(PASSAGES_PATH, "r", encoding="utf-8") as f:
        for line in f:
            passages.append(json.loads(line))
    return passages


def build_or_load_indexes(passages: list[dict]):
    # 1. Sparse (BM25)
    if BM25_CACHE.exists():
        with open(BM25_CACHE, "rb") as f:
            bm25 = pickle.load(f)
    else:
        print("Building BM25 index over", len(passages), "passages...")
        tokenized = [tokenize(p["text"]) for p in passages]
        bm25 = BM25Okapi(tokenized)
        with open(BM25_CACHE, "wb") as f:
            pickle.dump(bm25, f)

    # 2. Dense (Sentence-Transformers)
    model = SentenceTransformer(MODEL_NAME)
    if DENSE_CACHE.exists():
        embeddings = np.load(DENSE_CACHE)
    else:
        print("Encoding Dense embeddings over", len(passages), "passages...")
        texts = [p["text"] for p in passages]
        embeddings = model.encode(texts, batch_size=64, show_progress_bar=True, normalize_embeddings=True)
        np.save(DENSE_CACHE, embeddings)

    return bm25, embeddings, model


def matches_filters(p: dict, filters: dict | None) -> bool:
    if not filters:
        return True
    court = filters.get("court")
    if court is not None:
        if (p.get("court") or "").lower() != court.lower():
            return False
    doc_type = filters.get("document_type")
    if doc_type is not None:
        if (p.get("document_type") or "").lower() != doc_type.lower():
            return False
    date_from = filters.get("date_from")
    date_to = filters.get("date_to")
    d = p.get("decision_date")
    if date_from is not None:
        if d is None or d < date_from:
            return False
    if date_to is not None:
        if d is None or d > date_to:
            return False
    return True


def search_sparse(query: str, passages: list[dict], bm25: BM25Okapi, top_k: int = 20, filters: dict | None = None):
    scores = bm25.get_scores(tokenize(query))
    ranked_idx = np.argsort(scores)[::-1]
    results = []
    for idx in ranked_idx:
        p = passages[idx]
        if matches_filters(p, filters):
            results.append({**p, "score": float(scores[idx]), "rank_source": "sparse"})
            if len(results) >= top_k:
                break
    return results


def search_dense(query: str, passages: list[dict], embeddings: np.ndarray, model: SentenceTransformer, top_k: int = 20, filters: dict | None = None):
    q_emb = model.encode([query], normalize_embeddings=True)[0]
    scores = embeddings @ q_emb
    ranked_idx = np.argsort(scores)[::-1]
    results = []
    for idx in ranked_idx:
        p = passages[idx]
        if matches_filters(p, filters):
            results.append({**p, "score": float(scores[idx]), "rank_source": "dense"})
            if len(results) >= top_k:
                break
    return results


def search_hybrid(query: str, passages: list[dict], bm25: BM25Okapi, embeddings: np.ndarray, model: SentenceTransformer, top_k: int = 20, filters: dict | None = None, rrf_k: int = 60):
    sparse_res = search_sparse(query, passages, bm25, top_k=100, filters=filters)
    dense_res = search_dense(query, passages, embeddings, model, top_k=100, filters=filters)

    rrf_scores: dict[str, float] = {}
    passage_map: dict[str, dict] = {}

    for rank, item in enumerate(sparse_res, start=1):
        pid = item["passage_id"]
        rrf_scores[pid] = rrf_scores.get(pid, 0.0) + 1.0 / (rrf_k + rank)
        passage_map[pid] = item

    for rank, item in enumerate(dense_res, start=1):
        pid = item["passage_id"]
        rrf_scores[pid] = rrf_scores.get(pid, 0.0) + 1.0 / (rrf_k + rank)
        passage_map[pid] = item

    sorted_pids = sorted(rrf_scores.keys(), key=lambda x: rrf_scores[x], reverse=True)[:top_k]
    return [{**passage_map[pid], "score": float(rrf_scores[pid]), "rank_source": "hybrid"} for pid in sorted_pids]


if __name__ == "__main__":
    passages = load_passages()
    bm25, embeddings, model = build_or_load_indexes(passages)
    print(f"Indexes ready! Passages: {len(passages)}, Embeddings shape: {embeddings.shape}")