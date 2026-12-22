import json
from pathlib import Path
import numpy as np
import torch
from torch.utils.data import Dataset, DataLoader
from transformers import AutoTokenizer, AutoModelForSequenceClassification
from sklearn.metrics import f1_score, classification_report

ROOT = Path(__file__).resolve().parents[2]
MEET_DIR = ROOT / "data" / "meetings"
ARTIFACTS_DIR = Path(__file__).resolve().parents[1] / "artifacts"
MODEL_OUT = ARTIFACTS_DIR / "meeting_classifier"
ARTIFACTS_DIR.mkdir(parents=True, exist_ok=True)

MODEL_NAME = "distilbert-base-uncased"
MAX_LEN = 192
BATCH_SIZE = 16
EPOCHS = 3
LR = 3e-5
CTX_CHARS = 120


def load_jsonl(path: Path) -> list[dict]:
    with open(path, "r", encoding="utf-8") as f:
        return [json.loads(line) for line in f if line.strip()]


def load_label_schema():
    schema = json.loads((MEET_DIR / "label_schema.json").read_text(encoding="utf-8"))
    if isinstance(schema, list):
        names = [x["name"] if isinstance(x, dict) else x for x in schema]
    elif isinstance(schema, dict) and "labels" in schema:
        raw = schema["labels"]
        names = [x["name"] if isinstance(x, dict) else x for x in raw]
    elif isinstance(schema, dict) and "id2label" in schema:
        id2l = schema["id2label"]
        names = [id2l[str(i)] for i in range(len(id2l))]
    else:
        names = list(schema.keys())
    label2id = {n: i for i, n in enumerate(names)}
    id2label = {i: n for i, n in enumerate(names)}
    return names, label2id, id2label


def build_examples(split_path: Path, label2id: dict[str, int]) -> list[dict]:
    rows = load_jsonl(split_path)
    examples = []
    txt_cache: dict[str, str] = {}

    for row in rows:
        src = row["source_file"]
        if src not in txt_cache:
            txt_cache[src] = (ROOT / src).read_text(encoding="utf-8")
        transcript = txt_cache[src]

        for sp in row.get("spans", []):
            s = sp["offset_start"]
            e = sp["offset_end"]
            span_text = sp.get("text", transcript[s:e])
            lbl_name = sp["label"]
            if lbl_name not in label2id:
                continue

            left = transcript[max(0, s - CTX_CHARS):s].replace("\n", " ").strip()
            right = transcript[e:min(len(transcript), e + CTX_CHARS)].replace("\n", " ").strip()
            inp = f"{left} [TARGET] {span_text} [/TARGET] {right}"

            examples.append({
                "meeting_id": row.get("meeting_id"),
                "source_file": src,
                "span_id": sp.get("span_id"),
                "speaker": sp.get("speaker"),
                "text": span_text,
                "input_text": inp,
                "label": label2id[lbl_name],
                "label_name": lbl_name,
                "offset_start": s,
                "offset_end": e,
            })
    return examples


class SpanDataset(Dataset):
    def __init__(self, examples, tokenizer):
        self.examples = examples
        self.tokenizer = tokenizer

    def __len__(self):
        return len(self.examples)

    def __getitem__(self, idx):
        ex = self.examples[idx]
        enc = self.tokenizer(
            ex["input_text"],
            truncation=True,
            padding="max_length",
            max_length=MAX_LEN,
            return_tensors="pt",
        )
        return {
            "input_ids": enc["input_ids"].squeeze(0),
            "attention_mask": enc["attention_mask"].squeeze(0),
            "labels": torch.tensor(ex["label"], dtype=torch.long),
        }


def evaluate(model, loader, device, label_names):
    model.eval()
    preds, gold = [], []
    with torch.no_grad():
        for batch in loader:
            ids = batch["input_ids"].to(device)
            mask = batch["attention_mask"].to(device)
            y = batch["labels"].to(device)
            logits = model(input_ids=ids, attention_mask=mask).logits
            p = torch.argmax(logits, dim=-1)
            preds.extend(p.cpu().numpy().tolist())
            gold.extend(y.cpu().numpy().tolist())

    macro_f1 = float(f1_score(gold, preds, labels=list(range(len(label_names))), average="macro", zero_division=0))
    report = classification_report(
        gold, preds, labels=list(range(len(label_names))), target_names=label_names, output_dict=True, zero_division=0
    )
    return macro_f1, report, preds, gold


def generate_client_a_minutes(eval_examples: list[dict], preds: list[int], id2label: dict[int, str]):
    buckets = {
        "FACT": [],
        "LEGAL_REFERENCE": [],
        "LEGAL_INTERPRETATION": [],
        "DOCUMENT_STATUS": [],
        "ACTION_ITEM": [],
        "DECISION": [],
        "RECOMMENDATION": [],
        "OPEN_QUESTION": [],
        "RISK": [],
        "SCHEDULED_EVENT": [],
        "DEADLINE": [],
        "OTHER": [],
    }
    for ex, p in zip(eval_examples, preds):
        if "client_a_meeting.txt" not in (ex.get("source_file") or ""):
            continue
        role = id2label[p]
        entry = {
            "span_id": ex["span_id"],
            "speaker": ex.get("speaker") or "not stated",
            "text": ex["text"],
            "offset_start": ex["offset_start"],
            "offset_end": ex["offset_end"],
            "assignee": ex.get("speaker") or "not stated",
            "deadline": "not stated",
        }
        buckets.setdefault(role, []).append(entry)

    out_path = ARTIFACTS_DIR / "client_a_minutes.json"
    out_path.write_text(json.dumps(buckets, ensure_ascii=False, indent=2), encoding="utf-8")
    return out_path


def run():
    device = torch.device("mps" if torch.backends.mps.is_available() else "cpu")
    print("Using device:", device)

    label_names, label2id, id2label = load_label_schema()
    print(f"Loaded {len(label_names)} labels:", label_names)

    train_ex = build_examples(MEET_DIR / "train.jsonl", label2id)
    dev_ex = build_examples(MEET_DIR / "dev.jsonl", label2id)
    eval_ex = build_examples(MEET_DIR / "public_eval.jsonl", label2id)
    print(f"Spans -> train: {len(train_ex)}, dev: {len(dev_ex)}, public_eval: {len(eval_ex)}")

    tokenizer = AutoTokenizer.from_pretrained(MODEL_NAME)
    train_loader = DataLoader(SpanDataset(train_ex, tokenizer), batch_size=BATCH_SIZE, shuffle=True)
    dev_loader = DataLoader(SpanDataset(dev_ex, tokenizer), batch_size=BATCH_SIZE)
    eval_loader = DataLoader(SpanDataset(eval_ex, tokenizer), batch_size=BATCH_SIZE)

    model = AutoModelForSequenceClassification.from_pretrained(
        MODEL_NAME, num_labels=len(label_names), id2label=id2label, label2id=label2id
    ).to(device)

    # 1. Baseline (initial 12-label head, before fine-tuning)
    init_f1, init_report, _, _ = evaluate(model, eval_loader, device, label_names)
    print(f"\n[Initial Baseline] public_eval Macro-F1: {init_f1:.4f}")

    # 2. Fine-tune
    optimizer = torch.optim.AdamW(model.parameters(), lr=LR)
    history = []
    for epoch in range(1, EPOCHS + 1):
        model.train()
        total_loss = 0.0
        for batch in train_loader:
            optimizer.zero_grad()
            ids = batch["input_ids"].to(device)
            mask = batch["attention_mask"].to(device)
            y = batch["labels"].to(device)
            out = model(input_ids=ids, attention_mask=mask, labels=y)
            out.loss.backward()
            optimizer.step()
            total_loss += float(out.loss.item())

        dev_f1, _, _, _ = evaluate(model, dev_loader, device, label_names)
        avg_loss = total_loss / max(len(train_loader), 1)
        history.append({"epoch": epoch, "train_loss": round(avg_loss, 4), "dev_macro_f1": round(dev_f1, 4)})
        print(f"  Epoch {epoch}/{EPOCHS} | loss={avg_loss:.4f} | dev Macro-F1={dev_f1:.4f}")

    # 3. Evaluate fine-tuned model on public_eval
    ft_f1, ft_report, ft_preds, _ = evaluate(model, eval_loader, device, label_names)
    print(f"\n[Fine-Tuned Model] public_eval Macro-F1: {ft_f1:.4f}")

    # 4. Save model + tokenizer + metrics + Client A minutes
    MODEL_OUT.mkdir(parents=True, exist_ok=True)
    model.save_pretrained(MODEL_OUT)
    tokenizer.save_pretrained(MODEL_OUT)

    minutes_path = generate_client_a_minutes(eval_ex, ft_preds, id2label)

    metrics = {
        "model_name": MODEL_NAME,
        "device": str(device),
        "epochs": EPOCHS,
        "train_spans": len(train_ex),
        "dev_spans": len(dev_ex),
        "public_eval_spans": len(eval_ex),
        "initial_macro_f1": round(init_f1, 4),
        "finetuned_macro_f1": round(ft_f1, 4),
        "history": history,
        "initial_per_class": {k: init_report[k] for k in label_names},
        "finetuned_per_class": {k: ft_report[k] for k in label_names},
    }
    out_path = ARTIFACTS_DIR / "task4_meeting_eval.json"
    out_path.write_text(json.dumps(metrics, ensure_ascii=False, indent=2), encoding="utf-8")
    print(f"Saved model to {MODEL_OUT}")
    print(f"Saved metrics to {out_path}")
    print(f"Saved Client A minutes to {minutes_path}")


if __name__ == "__main__":
    run()