import re

PATTERNS = {
    "AMOUNT": r"(?:INR|Rs\.?|₹)\s*[\d,]+(?:\.\d{1,2})?|[\d,]+\s*रुपये",
    "DATE": r"\b\d{1,2}\s+(?:January|February|March|April|May|June|July|August|September|October|November|December)\s+\d{4}\b|\b\d{4}-\d{2}-\d{2}\b",
    "LAW_REF": r"\bSection\s+\d+[A-Za-z]?\b|\bArticle\s+\d+[A-Za-z]?\b",
    "INVOICE_REF": r"\b(?:OCR|INV|A-CEDAR)-\d{2,4}(?:-\d+)?\b",
}


def extract_entities(text: str) -> list[dict]:
    entities = []
    for label, pattern in PATTERNS.items():
        for m in re.finditer(pattern, text, flags=re.IGNORECASE):
            entities.append({
                "label": label,
                "text": m.group(0),
                "start": m.start(),
                "end": m.end(),
            })
    entities.sort(key=lambda x: x["start"])
    return entities