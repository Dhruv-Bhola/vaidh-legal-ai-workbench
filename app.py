import json
import sys
from pathlib import Path
import pandas as pd
import streamlit as st

# Add src/ to Python path so internal imports like `from search import ...` work
sys.path.insert(0, str(Path(__file__).resolve().parent / "src"))

from src.ner import extract_entities
from src.search import load_passages, build_or_load_indexes, search_sparse, search_dense, search_hybrid
from src.eval_task2 import Q10_QUESTION

st.set_page_config(page_title="Vaidh — Legal AI Workbench", layout="wide")
ARTIFACTS_DIR = Path(__file__).resolve().parent / "artifacts"


def load_json(name: str):
    p = ARTIFACTS_DIR / name
    return json.loads(p.read_text(encoding="utf-8")) if p.exists() else {}


@st.cache_resource
def get_search_engine():
    passages = load_passages()
    bm25, embeddings, model = build_or_load_indexes(passages)
    return passages, bm25, embeddings, model


st.title("⚖️ Vaidh — Applied AI Legal Workbench")
st.caption("Exploration Lab, IIT Kanpur • Local CPU/MPS Prototype • Strict Client Isolation")

# Sidebar: Client Isolation (Task 5)
st.sidebar.header("Active Client Workspace")
active_client = st.sidebar.radio("Select Matter", ["matter-a", "matter-b"], index=0)
reply_version = "response_v2_p1"
if active_client == "matter-a":
    reply_version = st.sidebar.radio(
        "Client A Reply Version",
        ["response_v1_p1", "response_v2_p1"],
        index=1,
        format_func=lambda x: "Original (v1 — 28 March)" if "v1" in x else "Corrected (v2 — 30 March)",
    )
st.sidebar.info(f"Isolation enforced: Only **shared public law** and **{active_client}** private records are accessible.")

tabs = st.tabs([
    "1. Documents & OCR",
    "2. Search & GraphRAG",
    "3. Reranker (Task 3)",
    "4. Claims & Minutes (Task 4)",
    "5. Dependability (Task 5)",
])

# --- TAB 1: TASK 1 ---
with tabs[0]:
    st.subheader("Task 1: PDF Extraction, OCR, NER & Versioning")
    reg = load_json("doc_registry.json")
    t1_metrics = load_json("task1_metrics.json")

    if reg:
        visible_docs = [
            d for d in reg["documents"]
            if d["scope"] == "public" or d["matter_id"] == active_client
        ]
        doc_names = [f"{d['doc_id']} ({d['matter_id']} | {d['method']} | {d['version']})" for d in visible_docs]
        sel = st.selectbox("Open Extracted Document", range(len(visible_docs)), format_func=lambda i: doc_names[i])
        d = visible_docs[sel]
        if d["doc_id"] == "response_v1_p1" and reply_version == "response_v2_p1":
            st.warning("Newer copy exists: **response_v2.pdf (30 March 2026)**. Showing original citation source (`v1`).")

        col1, col2 = st.columns([2, 1])
        with col1:
            st.text_area("Extracted Text", d["text"], height=260)
        with col2:
            st.markdown("**Metadata**")
            st.json({"doc_id": d["doc_id"], "path": d["path"], "method": d["method"], "version": d["version"], "sha256": d["sha256"][:16] + "..."})
            ents = extract_entities(d["text"])
            if ents:
                st.markdown("**Extracted Entities (NER)**")
                st.dataframe(pd.DataFrame(ents), use_container_width=True, height=160)

        st.markdown("**Duplicate Check (Hindi Statute)**")
        st.json(reg["duplicates"])

    if t1_metrics:
        st.markdown("**OCR Evaluation (CER against synthetic ground truth)**")
        st.dataframe(pd.DataFrame(t1_metrics["ocr_evaluation"]), use_container_width=True)

# --- TAB 2: TASK 2 ---
with tabs[1]:
    st.subheader("Task 2: Sparse, Dense & Hybrid Legal Search (244 docs / 1M words)")
    passages, bm25, embeddings, model = get_search_engine()
    c1, c2 = st.columns([3, 1])
    with c1:
        q_in = st.text_input("Ask a legal question", value=Q10_QUESTION)
    with c2:
        mode = st.selectbox("Search Method", ["hybrid", "sparse", "dense"])

    if st.button("Search Legal Library"):
        if mode == "sparse":
            hits = search_sparse(q_in, passages, bm25, top_k=5)
        elif mode == "dense":
            hits = search_dense(q_in, passages, embeddings, model, top_k=5)
        else:
            hits = search_hybrid(q_in, passages, bm25, embeddings, model, top_k=5)
        for i, h in enumerate(hits, 1):
            with st.expander(f"#{i} | {h['document_id']} | score={h['score']:.4f} | offsets {h['offset_start']}-{h['offset_end']}"):
                st.write(h["text"])

    t2 = load_json("task2_search_eval.json")
    if t2:
        st.markdown("**Public Evaluation Averages (Q01–Q10)**")
        st.dataframe(pd.DataFrame(t2["averages"]).T, use_container_width=True)

    g2 = load_json("task2_graph_eval.json")
    if g2:
        st.markdown(f"**Mini GraphRAG ({len(g2['graph_records'])} records, {g2['num_nodes']} nodes, {g2['num_edges']} edges)**")
        st.dataframe(pd.DataFrame([
            {"Setting": "Graph OFF", **g2["avg_graph_off"]},
            {"Setting": "Graph ON", **g2["avg_graph_on"]},
        ]), use_container_width=True)

# --- TAB 3: TASK 3 ---
with tabs[2]:
    st.subheader("Task 3: Trained Reranker & Ablation")
    t3 = load_json("task3_eval.json")
    if t3:
        st.write(f"Checked pairs: **{t3['total_pairs']}** (Train: {t3['train_pairs']} | Val: {t3['val_pairs']} | Preferred: `{t3['preferred_config']}`)")
        st.markdown("**Validation MRR@5 (Held-out Families)**")
        st.json(t3["val_mrr@5"])
        st.markdown("**Public Evaluation Averages (Same Hybrid Top-20 Pool)**")
        st.dataframe(pd.DataFrame(t3["public_eval_averages"]).T, use_container_width=True)

# --- TAB 4: TASK 4 ---
with tabs[3]:
    st.subheader("Task 4: Evidence Comparison, Claim Checks & Meeting Minutes")
    t4c = load_json("task4_claims_eval.json")
    if active_client == "matter-a" and t4c:
        st.markdown("**Client A Payment Account Comparison**")
        st.dataframe(pd.DataFrame(t4c["comparison"]).T[["party_statement_by", "status", "amount", "payment_date"]], use_container_width=True)
        st.markdown("**Claim Checks (C01–C09)**")
        st.json(t4c["claim_check_metrics"])
        st.dataframe(pd.DataFrame(t4c["claim_results"]), use_container_width=True)
    else:
        st.info("Client A's payment comparison and private claim checks are hidden under **matter-b** isolation.")

    t4m = load_json("task4_meeting_eval.json")
    if t4m:
        st.markdown(f"**Semantic Role Classifier (12 Roles) — Initial Macro-F1: `{t4m['initial_macro_f1']}` → Fine-Tuned Macro-F1: `{t4m['finetuned_macro_f1']}`**")
        st.dataframe(pd.DataFrame(t4m["history"]), use_container_width=True)

    if active_client == "matter-a":
        mins = load_json("client_a_minutes.json")
        if mins:
            st.markdown("**Client A Structured Meeting Minutes (`client_a_meeting.txt`)**")
            for role, items in mins.items():
                if items:
                    with st.expander(f"{role} ({len(items)})"):
                        for it in items:
                            st.markdown(f"- **{it['speaker']}** (`{it['offset_start']}–{it['offset_end']}`): {it['text']}")
    else:
        st.error("Access Denied: Client A's meeting transcript and generated minutes are isolated from **matter-b**.")

# --- TAB 5: TASK 5 ---
with tabs[4]:
    st.subheader("Task 5: Dependability, Latency/RAM & Failure Handling")
    t5 = load_json("task5_benchmark.json")
    if t5:
        st.dataframe(pd.DataFrame([
            {"Mode": "Before (Uncached Reload)", "Mean (ms)": t5["before_uncached_reload"]["mean_ms"], "Median (ms)": t5["before_uncached_reload"]["median_ms"]},
            {"Mode": "After (Cached In-Memory)", "Mean (ms)": t5["after_cached_in_memory"]["mean_ms"], "Median (ms)": t5["after_cached_in_memory"]["median_ms"]},
        ]), use_container_width=True)
        st.write(f"Speedup: **{t5['speedup_pct']}%** | Peak RAM: **{t5['after_cached_in_memory']['peak_ram_mib']} MiB**")
        st.markdown("**Simulated Failure Check**")
        st.json(t5["simulated_failure"])