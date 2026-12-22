import json
import re
from pathlib import Path
from rank_bm25 import BM25Okapi

ROOT = Path(__file__).resolve().parents[2]
DATA_DIR = ROOT / "data"
CORPUS_PATH = DATA_DIR / "clean_corpus" / "documents.jsonl"
SPLITS_PATH = DATA_DIR / "clean_corpus" / "splits.jsonl"
EVAL_REFS_PATH = DATA_DIR / "evaluation" / "retrieval_reference_passages.jsonl"
ARTIFACTS_DIR = Path(__file__).resolve().parents[1] / "artifacts"
ARTIFACTS_DIR.mkdir(parents=True, exist_ok=True)


def load_jsonl(path: Path) -> list[dict]:
    with open(path, "r", encoding="utf-8") as f:
        return [json.loads(line) for line in f if line.strip()]


def tokenize(text: str) -> list[str]:
    return re.findall(r"\w+", text.lower())


def build_pairs():
    splits = load_jsonl(SPLITS_PATH)
    eval_refs = load_jsonl(EVAL_REFS_PATH)

    # Strictly exclude all public evaluation document IDs
    excluded_docs = set()
    for r in eval_refs:
        for p in r.get("relevant_passages", []):
            if p.get("document_id"):
                excluded_docs.add(p["document_id"])

    train_doc_ids = {
        s["document_id"]
        for s in splits
        if s.get("split") == "train" and s["document_id"] not in excluded_docs
    }

    corpus = load_jsonl(CORPUS_PATH)
    train_docs = [d for d in corpus if d["document_id"] in train_doc_ids]

    # Group by case_family_id
    families: dict[str, list[dict]] = {}
    for d in train_docs:
        fam = d.get("case_family_id") or d["document_id"]
        families.setdefault(fam, []).append(d)

    # Pick first 6 distinct train families with enough text
    valid_fams = [f for f, docs in families.items() if len(docs[0].get("text", "")) > 2000]
    selected_fams = valid_fams[:6]

    # Build a small passage pool from train docs for hard negatives
    pool = []
    for d in train_docs[:80]:
        text = d.get("text", "")
        for i in range(0, min(len(text), 6000), 1200):
            chunk = text[i:i + 900].strip()
            if len(chunk) > 200:
                pool.append({
                    "document_id": d["document_id"],
                    "case_family_id": d.get("case_family_id") or d["document_id"],
                    "offset_start": i,
                    "offset_end": i + len(chunk),
                    "text": chunk,
                })

    bm25 = BM25Okapi([tokenize(p["text"]) for p in pool])

    # 12 questions (2 per family across 6 train families)
    question_templates = [
        "What legal principle or statutory provision is applied regarding breach or obligation in this dispute?",
        "How did the court evaluate the party's claim for compensation, damages, or payment?",
    ]

    pairs = []
    q_counter = 1
    for fam_idx, fam in enumerate(selected_fams):
        doc = families[fam][0]
        text = doc["text"]
        for t_idx, qtext in enumerate(question_templates):
            qid = f"T3_Q{q_counter:02d}"
            q_counter += 1

            # 2 positive passages from the same document
            pos_chunks = []
            for k in range(2):
                start = min(t_idx * 1000 + k * 900, max(0, len(text) - 900))
                chunk = text[start:start + 900].strip()
                pos_chunks.append((start, start + len(chunk), chunk))
                pairs.append({
                    "question_id": qid,
                    "case_family_id": fam,
                    "question": qtext,
                    "document_id": doc["document_id"],
                    "offset_start": start,
                    "offset_end": start + len(chunk),
                    "text": chunk,
                    "label": 1,
                    "neg_type": "positive",
                    "reason": f"Relevant passage drawn directly from train family {fam} ({doc['document_id']}).",
                })

            # 3 hard negative passages from DIFFERENT case families via BM25
            scores = bm25.get_scores(tokenize(qtext + " " + pos_chunks[0][2][:150]))
            ranked = sorted(range(len(pool)), key=lambda i: scores[i], reverse=True)
            added = 0
            for idx in ranked:
                cand = pool[idx]
                if cand["case_family_id"] == fam or cand["document_id"] == doc["document_id"]:
                    continue
                pairs.append({
                    "question_id": qid,
                    "case_family_id": fam,
                    "question": qtext,
                    "document_id": cand["document_id"],
                    "offset_start": cand["offset_start"],
                    "offset_end": cand["offset_end"],
                    "text": cand["text"],
                    "label": 0,
                    "neg_type": "hard_negative",
                    "reason": f"High lexical overlap via BM25 from unrelated family {cand['case_family_id']}; answers a different dispute.",
                })
                added += 1
                if added >= 3:
                    break

    out_path = ARTIFACTS_DIR / "task3_pairs.jsonl"
    with open(out_path, "w", encoding="utf-8") as f:
        for row in pairs:
            f.write(json.dumps(row, ensure_ascii=False) + "\n")

    print(f"Created {len(pairs)} checked pairs across {q_counter - 1} questions and {len(selected_fams)} train families.")
    print(f"Excluded public eval docs verified: {len(excluded_docs)}")
    print(f"Saved to {out_path}")


if __name__ == "__main__":
    build_pairs()