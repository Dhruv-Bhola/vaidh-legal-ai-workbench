import json
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
CORPUS_PATH = ROOT / "data" / "clean_corpus" / "documents.jsonl"
ARTIFACTS_DIR = Path(__file__).resolve().parents[1] / "artifacts"
ARTIFACTS_DIR.mkdir(parents=True, exist_ok=True)

CHUNK_SIZE = 1200   # characters
OVERLAP = 200       # characters


def run_chunking():
    out_path = ARTIFACTS_DIR / "passages.jsonl"
    doc_count = 0
    total_words = 0
    passage_count = 0

    with open(CORPUS_PATH, "r", encoding="utf-8") as fin, \
         open(out_path, "w", encoding="utf-8") as fout:
        for line in fin:
            rec = json.loads(line)
            doc_id = rec["document_id"]
            text = rec["text"]
            doc_count += 1
            total_words += rec.get("word_count", len(text.split()))

            start = 0
            idx = 0
            n = len(text)
            while start < n:
                end = min(start + CHUNK_SIZE, n)
                chunk_text = text[start:end]
                passage = {
                    "passage_id": f"{doc_id}__p{idx}",
                    "document_id": doc_id,
                    "case_family_id": rec.get("case_family_id"),
                    "document_type": rec.get("document_type"),
                    "court": rec.get("court"),
                    "decision_date": rec.get("decision_date"),
                    "language": rec.get("language"),
                    "text_sha256": rec.get("text_sha256"),
                    "offset_start": start,
                    "offset_end": end,
                    "text": chunk_text,
                }
                fout.write(json.dumps(passage, ensure_ascii=False) + "\n")
                passage_count += 1
                idx += 1
                if end == n:
                    break
                start = end - OVERLAP

    meta = {
        "total_documents": doc_count,
        "total_words": total_words,
        "total_passages": passage_count,
        "chunk_size_chars": CHUNK_SIZE,
        "overlap_chars": OVERLAP,
    }
    (ARTIFACTS_DIR / "corpus_stats.json").write_text(json.dumps(meta, indent=2), encoding="utf-8")
    print("Chunking complete:", meta)


if __name__ == "__main__":
    run_chunking()