import json
import pickle
import re
from pathlib import Path
import numpy as np
from sklearn.linear_model import LogisticRegression
from sentence_transformers import SentenceTransformer

from search import load_passages, build_or_load_indexes, search_hybrid
from eval_task2 import load_jsonl, build_ref_map, extract_filters, score_top5_docs, Q10_QUESTION

ROOT = Path(__file__).resolve().parents[2]
EVAL_DIR = ROOT / "data" / "evaluation"
ARTIFACTS_DIR = Path(__file__).resolve().parents[1] / "artifacts"
PAIRS_PATH = ARTIFACTS_DIR / "task3_pairs.jsonl"


def tokenize(text: str) -> set[str]:
    return set(re.findall(r"\w+", text.lower()))


def featurize(question: str, passage: str, q_emb: np.ndarray, p_emb: np.ndarray, mode: str) -> list[float]:
    cos = float(np.dot(q_emb, p_emb))
    if mode == "embed_only":
        return [cos]
    qt = tokenize(question)
    pt = tokenize(passage)
    overlap = len(qt & pt) / max(len(qt), 1)
    jaccard = len(qt & pt) / max(len(qt | pt), 1)
    len_ratio = min(len(passage) / 1000.0, 2.0)
    return [cos, overlap, jaccard, len_ratio]


def eval_validation_mrr(val_rows: list[dict], model_clf: LogisticRegression, X_val: np.ndarray) -> float:
    scores = model_clf.predict_proba(X_val)[:, 1]
    by_q: dict[str, list[tuple[float, int]]] = {}
    for row, s in zip(val_rows, scores):
        by_q.setdefault(row["question_id"], []).append((float(s), int(row["label"])))

    mrrs = []
    for qid, items in by_q.items():
        items.sort(key=lambda x: x[0], reverse=True)
        rr = 0.0
        for rank, (_, lbl) in enumerate(items[:5], start=1):
            if lbl == 1:
                rr = 1.0 / rank
                break
        mrrs.append(rr)
    return float(np.mean(mrrs)) if mrrs else 0.0


def run():
    pairs = load_jsonl(PAIRS_PATH)
    fams = sorted({r["case_family_id"] for r in pairs})
    val_fams = set(fams[-2:])
    train_rows = [r for r in pairs if r["case_family_id"] not in val_fams]
    val_rows = [r for r in pairs if r["case_family_id"] in val_fams]

    enc = SentenceTransformer("all-MiniLM-L6-v2")
    q_texts = [r["question"] for r in pairs]
    p_texts = [r["text"] for r in pairs]
    q_embs = enc.encode(q_texts, normalize_embeddings=True)
    p_embs = enc.encode(p_texts, normalize_embeddings=True)

    pair_emb = {i: (q_embs[i], p_embs[i]) for i in range(len(pairs))}
    train_idx = [i for i, r in enumerate(pairs) if r["case_family_id"] not in val_fams]
    val_idx = [i for i, r in enumerate(pairs) if r["case_family_id"] in val_fams]

    configs = ["embed_only", "embed_plus_lexical"]
    val_scores = {}
    final_models = {}

    for cfg in configs:
        X_tr = np.array([featurize(pairs[i]["question"], pairs[i]["text"], *pair_emb[i], cfg) for i in train_idx])
        y_tr = np.array([pairs[i]["label"] for i in train_idx])
        X_va = np.array([featurize(pairs[i]["question"], pairs[i]["text"], *pair_emb[i], cfg) for i in val_idx])

        clf = LogisticRegression(random_state=42)
        clf.fit(X_tr, y_tr)
        val_mrr = eval_validation_mrr(val_rows, clf, X_va)
        val_scores[cfg] = round(val_mrr, 4)

        # Retrain on all pairs and freeze
        X_all = np.array([featurize(pairs[i]["question"], pairs[i]["text"], *pair_emb[i], cfg) for i in range(len(pairs))])
        y_all = np.array([pairs[i]["label"] for i in range(len(pairs))])
        clf_full = LogisticRegression(random_state=42)
        clf_full.fit(X_all, y_all)
        final_models[cfg] = clf_full
        with open(ARTIFACTS_DIR / f"reranker_{cfg}.pkl", "wb") as f:
            pickle.dump(clf_full, f)

    preferred = max(val_scores, key=val_scores.get)

    # Evaluate on Task 2's Q01-Q10 using same Hybrid top-20 pool
    queries = load_jsonl(EVAL_DIR / "retrieval_queries.jsonl")
    refs = load_jsonl(EVAL_DIR / "retrieval_reference_passages.jsonl")
    ref_map = build_ref_map(refs)
    passages = load_passages()
    bm25, embeddings, s_model = build_or_load_indexes(passages)

    totals = {m: {"recall5": 0.0, "mrr5": 0.0} for m in ["hybrid", "embed_only", "embed_plus_lexical"]}
    per_query = []
    valid_q = 0

    for q in queries:
        qid = q.get("query_id") or q.get("id")
        qtext = q.get("question") or q.get("query") or Q10_QUESTION
        if qid == "Q10" or not qtext.strip():
            qtext = Q10_QUESTION
        filters = extract_filters(q)
        rel_docs = ref_map.get(qid, set())
        if rel_docs:
            valid_q += 1

        pool = search_hybrid(qtext, passages, bm25, embeddings, s_model, top_k=20, filters=filters)
        q_e = s_model.encode([qtext], normalize_embeddings=True)[0]
        p_e = s_model.encode([p["text"] for p in pool], normalize_embeddings=True) if pool else np.zeros((0, 384))

        row = {"query_id": qid, "pool_size": len(pool)}
        r_h, m_h, docs_h = score_top5_docs(pool, rel_docs)
        row["hybrid"] = {"recall@5": round(r_h, 4), "mrr@5": round(m_h, 4), "top5_docs": docs_h}
        if rel_docs:
            totals["hybrid"]["recall5"] += r_h
            totals["hybrid"]["mrr5"] += m_h

        for cfg in configs:
            if pool:
                X_p = np.array([featurize(qtext, pool[j]["text"], q_e, p_e[j], cfg) for j in range(len(pool))])
                sc = final_models[cfg].predict_proba(X_p)[:, 1]
                reranked = [x for _, x in sorted(zip(sc, pool), key=lambda t: t[0], reverse=True)]
            else:
                reranked = []
            r_c, m_c, docs_c = score_top5_docs(reranked, rel_docs)
            row[cfg] = {"recall@5": round(r_c, 4), "mrr@5": round(m_c, 4), "top5_docs": docs_c}
            if rel_docs:
                totals[cfg]["recall5"] += r_c
                totals[cfg]["mrr5"] += m_c
        per_query.append(row)

    averages = {
        m: {
            "avg_recall@5": round(totals[m]["recall5"] / max(valid_q, 1), 4),
            "avg_mrr@5": round(totals[m]["mrr5"] / max(valid_q, 1), 4),
        }
        for m in ["hybrid", "embed_only", "embed_plus_lexical"]
    }

    out = {
        "total_pairs": len(pairs),
        "train_pairs": len(train_rows),
        "val_pairs": len(val_rows),
        "val_families": sorted(val_fams),
        "val_mrr@5": val_scores,
        "preferred_config": preferred,
        "public_eval_averages": averages,
        "per_query": per_query,
    }
    out_path = ARTIFACTS_DIR / "task3_eval.json"
    out_path.write_text(json.dumps(out, ensure_ascii=False, indent=2), encoding="utf-8")

    print("\n=== Task 3 Reranker & Ablation Results ===")
    print("  Validation MRR@5:", val_scores, "| Preferred:", preferred)
    for m, s in averages.items():
        print(f"  {m:18s} -> Recall@5: {s['avg_recall@5']:.4f} | MRR@5: {s['avg_mrr@5']:.4f}")
    print(f"Saved to {out_path}")


if __name__ == "__main__":
    run()