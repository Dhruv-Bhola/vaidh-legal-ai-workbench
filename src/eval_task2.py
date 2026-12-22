import json
from pathlib import Path
from search import load_passages, build_or_load_indexes, search_sparse, search_dense, search_hybrid

ROOT = Path(__file__).resolve().parents[2]
EVAL_DIR = ROOT / "data" / "evaluation"
ARTIFACTS_DIR = Path(__file__).resolve().parents[1] / "artifacts"

# Fixed petition-derived question for Q10 (Client A petition.pdf)
Q10_QUESTION = (
    "Can a contractor claim unpaid money if they dispute the no-dues certificate they signed "
    "and allege coercion or partial payment?"
)


def load_jsonl(path: Path) -> list[dict]:
    with open(path, "r", encoding="utf-8") as f:
        return [json.loads(line) for line in f if line.strip()]


def build_ref_map(refs: list[dict]) -> dict[str, set[str]]:
    ref_map: dict[str, set[str]] = {}
    for r in refs:
        qid = r.get("query_id")
        if not qid:
            continue
        # Handle nested relevant_passages list
        passages_list = r.get("relevant_passages", [])
        if passages_list:
            for p in passages_list:
                doc_id = p.get("document_id")
                if doc_id:
                    ref_map.setdefault(qid, set()).add(doc_id)
        elif r.get("document_id"):
            ref_map.setdefault(qid, set()).add(r["document_id"])
    return ref_map


def extract_filters(q: dict) -> dict:
    f_src = q.get("filters") if isinstance(q.get("filters"), dict) else q
    return {
        "court": f_src.get("court"),
        "document_type": f_src.get("document_type"),
        "date_from": f_src.get("decision_date_from") or f_src.get("date_from"),
        "date_to": f_src.get("decision_date_to") or f_src.get("date_to"),
    }

def score_top5_docs(results: list[dict], relevant_docs: set[str]) -> tuple[float, float, list[str]]:
    seen = []
    for r in results:
        d = r["document_id"]
        if d not in seen:
            seen.append(d)
        if len(seen) >= 5:
            break

    if not relevant_docs:
        return 0.0, 0.0, seen

    hits = sum(1 for d in seen if d in relevant_docs)
    recall5 = hits / len(relevant_docs)

    mrr5 = 0.0
    for rank, d in enumerate(seen, start=1):
        if d in relevant_docs:
            mrr5 = 1.0 / rank
            break

    return recall5, mrr5, seen


def run_eval():
    queries = load_jsonl(EVAL_DIR / "retrieval_queries.jsonl")
    refs = load_jsonl(EVAL_DIR / "retrieval_reference_passages.jsonl")
    ref_map = build_ref_map(refs)

    passages = load_passages()
    bm25, embeddings, model = build_or_load_indexes(passages)

    per_query = []
    totals = {m: {"recall5": 0.0, "mrr5": 0.0} for m in ["sparse", "dense", "hybrid"]}
    valid_q = 0

    for q in queries:
        qid = q.get("query_id") or q.get("id")
        qtext = q.get("question") or q.get("query") or ""
        if qid == "Q10" or not qtext.strip():
            qtext = Q10_QUESTION

        filters = extract_filters(q)
        rel_docs = ref_map.get(qid, set())
        if rel_docs:
            valid_q += 1

        row = {"query_id": qid, "question": qtext, "filters": filters, "relevant_docs": sorted(rel_docs)}

        for method in ["sparse", "dense", "hybrid"]:
            if method == "sparse":
                res = search_sparse(qtext, passages, bm25, top_k=25, filters=filters)
            elif method == "dense":
                res = search_dense(qtext, passages, embeddings, model, top_k=25, filters=filters)
            else:
                res = search_hybrid(qtext, passages, bm25, embeddings, model, top_k=25, filters=filters)

            rec5, mrr5, top5_docs = score_top5_docs(res, rel_docs)
            row[method] = {
                "recall@5": round(rec5, 4),
                "mrr@5": round(mrr5, 4),
                "top5_docs": top5_docs,
                "top1_doc": top5_docs[0] if top5_docs else None,
            }
            if rel_docs:
                totals[method]["recall5"] += rec5
                totals[method]["mrr5"] += mrr5

        per_query.append(row)

    averages = {}
    for m in ["sparse", "dense", "hybrid"]:
        averages[m] = {
            "avg_recall@5": round(totals[m]["recall5"] / max(valid_q, 1), 4),
            "avg_mrr@5": round(totals[m]["mrr5"] / max(valid_q, 1), 4),
        }

    out = {
        "q10_derived_question": Q10_QUESTION,
        "num_queries": len(queries),
        "num_scored_queries": valid_q,
        "corpus_passages": len(passages),
        "averages": averages,
        "per_query": per_query,
    }
    out_path = ARTIFACTS_DIR / "task2_search_eval.json"
    out_path.write_text(json.dumps(out, ensure_ascii=False, indent=2), encoding="utf-8")

    print("\n=== Task 2 Search Evaluation (Recall@5 & MRR@5) ===")
    for m, s in averages.items():
        print(f"  {m.upper():6s} -> Recall@5: {s['avg_recall@5']:.4f} | MRR@5: {s['avg_mrr@5']:.4f}")
    print(f"Saved full results to {out_path}")


if __name__ == "__main__":
    run_eval()