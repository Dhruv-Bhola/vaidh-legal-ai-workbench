import json
import re
from pathlib import Path
from rapidfuzz.distance import Levenshtein

ROOT = Path(__file__).resolve().parents[2]
GT_PATH = ROOT / "data" / "references" / "ocr_ground_truth.jsonl"
ARTIFACTS_DIR = Path(__file__).resolve().parents[1] / "artifacts"


def norm_ws(s: str) -> str:
    return re.sub(r"\s+", " ", s).strip()


def cer(ref: str, hyp: str) -> float:
    if not ref:
        return 0.0 if not hyp else 1.0
    return Levenshtein.distance(ref, hyp) / len(ref)


def run_eval():
    reg = json.loads((ARTIFACTS_DIR / "doc_registry.json").read_text(encoding="utf-8"))
    by_path = {d["path"]: d for d in reg["documents"]}
    results = []

    with open(GT_PATH, "r", encoding="utf-8") as f:
        for line in f:
            gt = json.loads(line)
            doc = by_path[gt["path"]]
            ref_raw = gt["reference_text"]
            hyp_raw = doc["text"]
            ref_norm = norm_ws(ref_raw)
            hyp_norm = norm_ws(hyp_raw)
            results.append({
                "document_id": gt["document_id"],
                "language": gt["language"],
                "method": doc["method"],
                "exact_cer": round(cer(ref_raw, hyp_raw), 4),
                "ws_norm_cer": round(cer(ref_norm, hyp_norm), 4),
                "ref_chars": len(ref_raw),
                "negation_preserved": ("not" in hyp_raw.lower()) if gt["language"] == "en" else ("नहीं" in hyp_raw),
            })

    out_path = ARTIFACTS_DIR / "task1_metrics.json"
    out_path.write_text(json.dumps({"ocr_evaluation": results}, ensure_ascii=False, indent=2), encoding="utf-8")
    print("OCR Evaluation saved to", out_path)
    for r in results:
        print(r)


if __name__ == "__main__":
    run_eval()