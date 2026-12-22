import json
import re
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
DATA_DIR = ROOT / "data"
ARTIFACTS_DIR = Path(__file__).resolve().parents[1] / "artifacts"
REGISTRY_PATH = ARTIFACTS_DIR / "doc_registry.json"
CLAIM_CHECKS_PATH = DATA_DIR / "references" / "claim_checks.jsonl"

AMOUNT_RE = re.compile(r"(?:INR|Rs\.?|₹)\s*([\d,]+(?:\.\d{1,2})?)", re.IGNORECASE)
DATE_RE = re.compile(
    r"\b(\d{1,2}\s+(?:January|February|March|April|May|June|July|August|September|October|November|December)\s+\d{4})\b",
    re.IGNORECASE,
)


def load_jsonl(path: Path) -> list[dict]:
    with open(path, "r", encoding="utf-8") as f:
        return [json.loads(line) for line in f if line.strip()]


def extract_payment_fields(text: str, role_label: str) -> dict:
    # Find payment-related sentence dynamically
    sentences = re.split(r"(?<=[.!?])\s+|\n+", text)
    pay_sents = [
        s.strip()
        for s in sentences
        if any(k in s.lower() for k in ["paid", "received", "payment", "inr", "rs."])
    ]
    focus = " ".join(pay_sents) if pay_sents else text

    # Status
    fl = focus.lower()
    if "partially paid" in fl or "not been fully paid" in fl or "not fully paid" in fl or "balance" in fl:
        status = "partially_paid"
    elif "fully paid" in fl or "full payment" in fl or "no further amount" in fl or "paid in full" in fl:
        status = "fully_paid"
    else:
        status = "unknown"

    # Amount
    amounts = AMOUNT_RE.findall(focus)
    # Pick amount mentioned with paid/received if multiple
    amount = None
    for s in pay_sents:
        if any(k in s.lower() for k in ["received", "paid"]):
            m = AMOUNT_RE.search(s)
            if m:
                amount = f"INR {m.group(1)}"
                break
    if not amount and amounts:
        amount = f"INR {amounts[0]}"

    # Actual payment date (ignore invoice/due dates)
    pay_date = "missing"
    for s in pay_sents:
        sl = s.lower()
        if "invoice date" in sl or "due date" in sl:
            continue
        if "paid on" in sl or "payment date" in sl or "received on" in sl:
            m = DATE_RE.search(s)
            if m:
                pay_date = m.group(1)
                break
        if "not recorded" in sl or "omitted" in sl:
            pay_date = "missing"

    return {
        "party_statement_by": role_label,
        "status": status,
        "amount": amount or "missing",
        "payment_date": pay_date,
        "evidence_sentence": pay_sents[0] if pay_sents else text[:250],
    }


def check_claim(claim: str, cited: dict, matter_id: str) -> tuple[str, str]:
    cited_text = (cited.get("text") or cited.get("exact_text") or "").strip()
    cited_matter = cited.get("matter_id") or cited.get("owner") or matter_id

    # Enforce strict client isolation (C07 check)
    if cited_matter and matter_id and cited_matter != matter_id and cited_matter != "shared":
        return "unsupported", f"Client isolation violation: {matter_id} cannot cite private evidence from {cited_matter}."

    if not cited_text:
        return "needs_review", "Cited passage text is empty or missing."

    cl = claim.lower()
    tl = cited_text.lower()

    # Check amounts
    claim_amts = [a.replace(",", "") for a in AMOUNT_RE.findall(claim)]
    cited_amts = [a.replace(",", "") for a in AMOUNT_RE.findall(cited_text)]
    if claim_amts and cited_amts:
        if not all(a in cited_amts for a in claim_amts):
            return "unsupported", f"Amount mismatch: claim states {claim_amts}, cited text states {cited_amts}."

    # Check dates (e.g., C03 28 March vs C04 30 March counterfactual)
    claim_dates = [d.lower() for d in DATE_RE.findall(claim)]
    cited_dates = [d.lower() for d in DATE_RE.findall(cited_text)]
    if claim_dates:
        if not cited_dates:
            return "unsupported", f"Date missing in cited evidence: claim states {claim_dates}."
        if not all(d in cited_dates for d in claim_dates):
            return "unsupported", f"Date mismatch: claim states {claim_dates}, cited text states {cited_dates}."

    # Check negation contradiction
    if ("not" in tl or "no " in tl) and ("fully paid" in cl and "not" not in cl):
        return "unsupported", "Negation in cited text contradicts claim assertion."

    # Check keyword overlap for party assertion support
    if (claim_amts and all(a in cited_amts for a in claim_amts)) and (
        not claim_dates or all(d in cited_dates for d in claim_dates)
    ):
        return "supported", "Cited passage contains the claimed amount and date without contradiction (party assertion)."

    return "needs_review", "Insufficient lexical match to decide automatically."


def run():
    reg = json.loads(REGISTRY_PATH.read_text(encoding="utf-8"))
    by_id = {d["doc_id"]: d for d in reg["documents"]}

    petition = by_id["petition_p1"]["text"]
    resp_v1 = by_id["response_v1_p1"]["text"]
    resp_v2 = by_id["response_v2_p1"]["text"]

    comparison = {
        "petition": extract_payment_fields(petition, "Client A (Petition)"),
        "response_v1": extract_payment_fields(resp_v1, "Respondent (Original Reply v1)"),
        "response_v2": extract_payment_fields(resp_v2, "Respondent (Corrected Reply v2)"),
    }

    # Evaluate C01-C09
    claims = load_jsonl(CLAIM_CHECKS_PATH)
    results = []
    counts = {"supported": 0, "unsupported": 0, "needs_review": 0}
    correct = 0
    total_unsupported = 0
    false_accepts = 0
    total_supported = 0
    true_accepts = 0

    for c in claims:
        cid = c.get("claim_id") or c.get("id")
        claim_text = c.get("claim", "")
        matter_id = c.get("matter_id", "matter-a")
        cited = c.get("cited_evidence") or {}
        ref_status = c.get("reference_status", "")
        expected = "supported" if ref_status == "supported_as_party_assertion" else "unsupported"

        pred, reason = check_claim(claim_text, cited, matter_id)
        counts[pred] += 1

        if expected == "supported":
            total_supported += 1
            if pred == "supported":
                true_accepts += 1
                correct += 1
        else:
            total_unsupported += 1
            if pred == "unsupported":
                correct += 1
            elif pred == "supported":
                false_accepts += 1

        results.append({
            "claim_id": cid,
            "claim": claim_text,
            "expected": expected,
            "predicted": pred,
            "correct": pred == expected,
            "reason": reason,
        })

    accuracy = correct / max(len(claims), 1)
    far = false_accepts / max(total_unsupported, 1)

    out = {
        "comparison": comparison,
        "claim_check_metrics": {
            "total_claims": len(claims),
            "accuracy": round(accuracy, 4),
            "false_acceptance_rate": round(far, 4),
            "supported_accepted": f"{true_accepts}/{total_supported}",
            "decision_counts": counts,
        },
        "claim_results": results,
    }
    out_path = ARTIFACTS_DIR / "task4_claims_eval.json"
    out_path.write_text(json.dumps(out, ensure_ascii=False, indent=2), encoding="utf-8")

    print("\n=== Task 4 Part 1: Dynamic Comparison ===")
    for k, v in comparison.items():
        print(f"  {k:12s} -> status={v['status']}, amount={v['amount']}, date={v['payment_date']}")
    print("\n=== Task 4 Part 1: Claim Checks (C01-C09) ===")
    print(f"  Accuracy: {accuracy:.4f} | False Acceptance Rate: {far:.4f} | Counts: {counts}")
    print(f"Saved to {out_path}")


if __name__ == "__main__":
    run()