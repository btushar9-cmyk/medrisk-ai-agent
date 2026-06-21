import io, os, re, json, hashlib, sqlite3
from datetime import datetime
from pathlib import Path

import numpy as np
import pandas as pd
import streamlit as st
from pypdf import PdfReader
from docx import Document
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.metrics.pairwise import cosine_similarity
import plotly.express as px

APP_DIR = Path.home() / ".medrisk_ai_agent"
DB_PATH = APP_DIR / "agent.db"
APP_DIR.mkdir(exist_ok=True)

st.set_page_config(page_title="MedRisk AI Agent", page_icon="🛡️", layout="wide")

# This prototype is decision support only. It must not approve records or make patient-safety decisions.
ISO_RULES = {
    "ISO 13485:2016 / FDA QMSR": [
        "Documented linkage between design, production, post-market and corrective-action records.",
        "Controlled records, traceability, review/approval and effectiveness evidence are expected."
    ],
    "ISO 14971:2019": [
        "Hazard → hazardous situation → harm → risk control → verification of control effectiveness.",
        "Post-production information should be reviewed for new or changed risks."
    ],
    "21 CFR Part 820 (QMSR)": [
        "Use the organization’s controlled procedures and licensed standards; this app is not a compliance determination."
    ]
}

KEYWORDS = {
    "dfmea": ["dfmea", "design fmea", "failure mode", "design input", "design output"],
    "pfmea": ["pfmea", "process fmea", "process step", "occurrence", "detection", "control plan"],
    "capa": ["capa", "corrective action", "preventive action", "root cause", "effectiveness check"],
    "risk": ["risk management", "iso 14971", "hazard", "harm", "risk control", "residual risk", "risk file"],
    "complaint": ["complaint", "ncmr", "nonconformance", "deviation", "field", "trend"]
}


def db():
    con = sqlite3.connect(DB_PATH)
    con.execute("""CREATE TABLE IF NOT EXISTS documents (
        id TEXT PRIMARY KEY, name TEXT, filetype TEXT, uploaded_at TEXT, text TEXT
    )""")
    con.execute("""CREATE TABLE IF NOT EXISTS feedback (
        id INTEGER PRIMARY KEY AUTOINCREMENT, recommendation TEXT, decision TEXT, notes TEXT, created_at TEXT
    )""")
    con.commit()
    return con


def extract_text(uploaded):
    suffix = Path(uploaded.name).suffix.lower()
    raw = uploaded.getvalue()
    if suffix == ".pdf":
        reader = PdfReader(io.BytesIO(raw))
        return "\n".join(page.extract_text() or "" for page in reader.pages)
    if suffix == ".docx":
        doc = Document(io.BytesIO(raw))
        chunks = [p.text for p in doc.paragraphs]
        for table in doc.tables:
            for row in table.rows:
                chunks.append(" | ".join(cell.text for cell in row.cells))
        return "\n".join(chunks)
    if suffix in [".xlsx", ".xls", ".csv"]:
        if suffix == ".csv":
            frame = pd.read_csv(io.BytesIO(raw))
            return frame.to_csv(index=False)
        xl = pd.ExcelFile(io.BytesIO(raw))
        out = []
        for sheet in xl.sheet_names:
            frame = xl.parse(sheet)
            out.append(f"\n--- SHEET: {sheet} ---\n" + frame.to_csv(index=False))
        return "\n".join(out)
    if suffix == ".txt":
        return raw.decode("utf-8", errors="ignore")
    raise ValueError("Supported files: PDF, DOCX, XLSX/XLS, CSV, TXT")


def classify(text):
    low = text.lower()
    scores = {k: sum(low.count(x) for x in vals) for k, vals in KEYWORDS.items()}
    return [k for k, v in scores.items() if v > 0] or ["unclassified"]


def sentence_chunks(text, size=900):
    text = re.sub(r"\s+", " ", text).strip()
    return [text[i:i+size] for i in range(0, len(text), size) if text[i:i+size]]


def links(docs):
    all_chunks, meta = [], []
    for doc in docs:
        for c in sentence_chunks(doc[4]):
            all_chunks.append(c)
            meta.append({"name": doc[1], "types": classify(c)})
    if len(all_chunks) < 2:
        return []
    vec = TfidfVectorizer(stop_words="english", ngram_range=(1,2), max_features=6000)
    X = vec.fit_transform(all_chunks)
    sim = cosine_similarity(X)
    results = []
    for i in range(len(all_chunks)):
        for j in range(i+1, len(all_chunks)):
            shared = set(meta[i]["types"]) & set(meta[j]["types"])
            if sim[i,j] >= 0.22 and shared:
                results.append({"score": round(float(sim[i,j]),2), "a": meta[i]["name"], "b": meta[j]["name"], "topic": ", ".join(sorted(shared)), "evidence": all_chunks[i][:280]})
    return sorted(results, key=lambda x: x["score"], reverse=True)[:30]


def recommendations(docs):
    recs = []
    corpus = "\n".join(d[4] for d in docs).lower()
    present = {k for k, words in KEYWORDS.items() if any(w in corpus for w in words)}
    if "capa" in present and "risk" not in present:
        recs.append(("High", "CAPA found without clear risk-file linkage", "Verify whether the CAPA root cause, correction, corrective action and effectiveness check require updates to the risk-management file and residual-risk evaluation."))
    if "dfmea" in present and "pfmea" not in present:
        recs.append(("Medium", "DFMEA found without visible PFMEA linkage", "Review transfer of design failure modes and risk controls into manufacturing PFMEA, control plan and inspection/validation evidence."))
    if "pfmea" in present and "capa" not in present:
        recs.append(("Medium", "PFMEA found without visible CAPA linkage", "For recurring high-RPN/high-severity process issues, confirm criteria for CAPA escalation and track effectiveness after implementation."))
    if "complaint" in present and "risk" not in present:
        recs.append(("High", "Post-market / nonconformance signals lack visible risk link", "Assess trend data against the risk file: hazard, hazardous situation, harm, frequency, risk-control effectiveness, and whether risk acceptability changes."))
    if not recs:
        recs.append(("Review", "No deterministic cross-record gap found", "Use the linkage table and search results for a qualified reviewer to verify traceability and applicable procedures."))
    return recs


def trend_table(docs):
    rows = []
    for d in docs:
        text = d[4].lower()
        tags = classify(text)
        for t in tags:
            rows.append({"uploaded_at": d[3][:10], "record_type": t, "document": d[1], "signal_count": sum(text.count(k) for k in KEYWORDS.get(t, []))})
    return pd.DataFrame(rows)


def main():
    con = db()
    st.title("🛡️ MedRisk AI Agent")
    st.caption("AI-assisted traceability and trend decision support for DFMEA, PFMEA, CAPA and risk-management records.")
    st.warning("Decision-support prototype only. It does not make approvals, release decisions, medical decisions, or autonomous changes. Validate every output under your QMS and retain human reviewer evidence.")

    with st.sidebar:
        st.header("1. Upload controlled copies")
        uploaded = st.file_uploader("PDF, Word, Excel, CSV or TXT", type=["pdf","docx","xlsx","xls","csv","txt"], accept_multiple_files=True)
        if st.button("Ingest files", type="primary"):
            if not uploaded:
                st.info("Choose one or more files first.")
            else:
                added = 0
                for f in uploaded:
                    raw = f.getvalue()
                    ident = hashlib.sha256(raw).hexdigest()
                    existing = con.execute("SELECT 1 FROM documents WHERE id=?", (ident,)).fetchone()
                    if existing: continue
                    try:
                        text = extract_text(f)
                        con.execute("INSERT INTO documents VALUES (?,?,?,?,?)", (ident, f.name, Path(f.name).suffix.lower(), datetime.now().isoformat(), text))
                        added += 1
                    except Exception as e:
                        st.error(f"{f.name}: {e}")
                con.commit()
                st.success(f"Ingested {added} new file(s).")
        if st.button("Delete all local data"):
            con.execute("DELETE FROM documents"); con.execute("DELETE FROM feedback"); con.commit(); st.rerun()

    docs = con.execute("SELECT * FROM documents ORDER BY uploaded_at DESC").fetchall()
    tabs = st.tabs(["Dashboard", "Traceability links", "Trend signals", "Ask documents", "Governance"])

    with tabs[0]:
        c1,c2,c3 = st.columns(3)
        c1.metric("Documents", len(docs))
        c2.metric("Local database", str(DB_PATH))
        c3.metric("Recommendation mode", "Rules + retrieval")
        if docs:
            table = pd.DataFrame([{"File":d[1], "Type":d[2], "Uploaded":d[3], "Detected record types":", ".join(classify(d[4]))} for d in docs])
            st.dataframe(table, use_container_width=True, hide_index=True)
            st.subheader("Recommended human review actions")
            for severity, title, action in recommendations(docs):
                st.markdown(f"**{severity} — {title}**  \\n{action}")
                decision = st.selectbox(f"Reviewer decision: {title}", ["Not reviewed", "Accept", "Reject", "Needs investigation"], key=title)
                note = st.text_input("Reviewer rationale / evidence", key=title+"note")
                if st.button("Save review", key=title+"save"):
                    con.execute("INSERT INTO feedback(recommendation,decision,notes,created_at) VALUES (?,?,?,?)", (title,decision,note,datetime.now().isoformat())); con.commit(); st.success("Review evidence saved locally.")
        else:
            st.info("Upload DFMEA, PFMEA, CAPA, complaint, NCR/deviation, risk-management or control-plan files to begin.")

    with tabs[1]:
        if docs:
            link_rows = links(docs)
            if link_rows: st.dataframe(pd.DataFrame(link_rows), use_container_width=True, hide_index=True)
            else: st.info("Add more than one document or records with common terminology to generate candidate links.")

    with tabs[2]:
        if docs:
            trends = trend_table(docs)
            if not trends.empty:
                fig = px.bar(trends.groupby("record_type", as_index=False)["signal_count"].sum(), x="record_type", y="signal_count", title="Keyword-based risk / quality signals")
                st.plotly_chart(fig, use_container_width=True)
                st.caption("This is a transparent prototype signal count—not a validated statistical trend model. Connect controlled complaint/NCR/CAPA exports with dates and counts before using it for decisions.")

    with tabs[3]:
        q = st.text_input("Ask a question about the uploaded documents")
        if q and docs:
            chunks=[]; labels=[]
            for d in docs:
                for c in sentence_chunks(d[4]): chunks.append(c); labels.append(d[1])
            vect=TfidfVectorizer(stop_words="english"); X=vect.fit_transform(chunks+[q]); scores=cosine_similarity(X[-1], X[:-1]).flatten(); top=scores.argsort()[::-1][:5]
            st.subheader("Most relevant evidence")
            for i in top:
                if scores[i] > 0:
                    st.markdown(f"**{labels[i]}** — similarity {scores[i]:.2f}")
                    st.write(chunks[i])
            st.caption("Evidence retrieval is provided instead of unsupported automatic compliance conclusions.")

    with tabs[4]:
        st.subheader("Compliance design guardrails")
        for standard, controls in ISO_RULES.items():
            st.markdown(f"**{standard}**")
            for x in controls: st.write("• " + x)
        st.markdown("**Operational controls to add before production use:** access control/SSO, encryption, audit trail, record retention, validation protocol, model-change control, data-quality checks, role-based approval, cybersecurity review, and periodic performance monitoring.")

if __name__ == "__main__":
    main()
