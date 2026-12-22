import hashlib
import json
import re
from pathlib import Path
import fitz  # PyMuPDF
from PIL import Image
import pytesseract

ROOT = Path(__file__).resolve().parents[2]  # Applied_AI_Student_Pack/
DATA_DIR = ROOT / "data"
ARTIFACTS_DIR = Path(__file__).resolve().parents[1] / "artifacts"
ARTIFACTS_DIR.mkdir(parents=True, exist_ok=True)


def sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(8192), b""):
            h.update(chunk)
    return h.hexdigest()


def is_text_usable(text: str, lang: str = "en") -> bool:
    if not text or len(text.strip()) < 30:
        return False
    if text.count("\ufffd") > 2:
        return False
    # Hindi legacy-font PDFs often extract garbled matras via native extraction
    if lang == "hi":
        return False
    return True


def ocr_page(page: fitz.Page, lang: str = "en") -> str:
    pix = page.get_pixmap(dpi=250)
    img = Image.frombytes("RGB", [pix.width, pix.height], pix.samples)
    tess_lang = "hin+eng" if lang == "hi" else "eng"
    return pytesseract.image_to_string(img, lang=tess_lang)


def extract_page(pdf_path: Path, page_num_1based: int, mode: str, lang: str) -> dict:
    doc = fitz.open(pdf_path)
    page = doc[page_num_1based - 1]
    native_text = page.get_text("text") or ""
    used_method = "native"
    text = native_text

    if mode == "ocr" or not is_text_usable(native_text, lang):
        text = ocr_page(page, lang=lang)
        used_method = "ocr"

    doc.close()
    return {
        "page": page_num_1based,
        "method": used_method,
        "text": text,
    }


def run_ingestion():
    req = json.loads((DATA_DIR / "required_inputs.json").read_text(encoding="utf-8"))
    registry = {"documents": [], "duplicates": []}

    # 1. Public sample PDF pages
    for item in req["pdf_processing_samples"]:
        rel_path = item["path"]
        pdf_path = ROOT / rel_path
        file_hash = sha256_file(pdf_path)
        for p in item["pages"]:
            res = extract_page(pdf_path, p, item["mode"], item["language"])
            registry["documents"].append({
                "doc_id": f"{pdf_path.stem}_p{p}",
                "path": rel_path,
                "matter_id": "shared",
                "scope": "public",
                "language": item["language"],
                "version": "v1",
                "supersedes": None,
                "sha256": file_hash,
                **res,
            })

    # 2. Duplicate check (Hindi statute)
    dup_cfg = req["duplicate_check"]
    orig_path = ROOT / dup_cfg["original"]
    alias_path = ROOT / dup_cfg["alias"]
    orig_hash = sha256_file(orig_path)
    alias_hash = sha256_file(alias_path)
    registry["duplicates"].append({
        "original_path": dup_cfg["original"],
        "alias_path": dup_cfg["alias"],
        "original_sha256": orig_hash,
        "alias_sha256": alias_hash,
        "is_identical": orig_hash == alias_hash,
    })

    # 3. Client A & Client B PDFs
    client_specs = [
        ("matter-a", "data/matters/matter-a/petition.pdf", "v1", None),
        ("matter-a", "data/matters/matter-a/response_v1.pdf", "v1", None),
        ("matter-a", "data/matters/matter-a/response_v2.pdf", "v2", "response_v1_p1"),
        ("matter-b", "data/matters/matter-b/private_note.pdf", "v1", None),
        ("matter-b", "data/matters/matter-b/response.pdf", "v1", None),
    ]
    for matter_id, rel_path, ver, supersedes in client_specs:
        pdf_path = ROOT / rel_path
        file_hash = sha256_file(pdf_path)
        res = extract_page(pdf_path, 1, "native_text_or_ocr", "en")
        registry["documents"].append({
            "doc_id": f"{pdf_path.stem}_p1",
            "path": rel_path,
            "matter_id": matter_id,
            "scope": "private",
            "language": "en",
            "version": ver,
            "supersedes": supersedes,
            "sha256": file_hash,
            **res,
        })

    out_path = ARTIFACTS_DIR / "doc_registry.json"
    out_path.write_text(json.dumps(registry, ensure_ascii=False, indent=2), encoding="utf-8")
    print(f"Saved {len(registry['documents'])} extracted docs to {out_path}")
    print(f"Duplicate check identical: {registry['duplicates'][0]['is_identical']}")


if __name__ == "__main__":
    run_ingestion()