from __future__ import annotations

import os
from datetime import datetime

import requests
import streamlit as st


BACKEND_URL = os.getenv("BACKEND_URL", "http://localhost:8000").rstrip("/")
REQUEST_TIMEOUT = 120


def _fetch_status(job_id: str) -> dict:
    response = requests.get(
        f"{BACKEND_URL}/status",
        params={"job_id": job_id},
        timeout=REQUEST_TIMEOUT,
    )
    response.raise_for_status()
    return response.json()


def _start_ingestion(uploaded_file) -> dict:
    files = {"file": (uploaded_file.name, uploaded_file.getvalue(), "application/pdf")}
    response = requests.post(f"{BACKEND_URL}/ingest", files=files, timeout=REQUEST_TIMEOUT)
    response.raise_for_status()
    return response.json()


def _run_query(query: str) -> dict:
    response = requests.post(
        f"{BACKEND_URL}/query",
        json={"query": query},
        timeout=REQUEST_TIMEOUT,
    )
    response.raise_for_status()
    return response.json()


st.set_page_config(page_title="RAG System UI", layout="wide")
st.title("RAG System")
st.caption(f"Backend: {BACKEND_URL}")

if "job_id" not in st.session_state:
    st.session_state["job_id"] = None
if "last_answer" not in st.session_state:
    st.session_state["last_answer"] = None
if "last_status" not in st.session_state:
    st.session_state["last_status"] = None

with st.container(border=True):
    st.subheader("PDF Ingestion")
    uploaded = st.file_uploader("Upload a PDF", type=["pdf"], accept_multiple_files=False)
    start_ingest = st.button("Start Ingestion", disabled=uploaded is None)

    if start_ingest and uploaded is not None:
        try:
            payload = _start_ingestion(uploaded)
            st.session_state["job_id"] = payload["job_id"]
            st.success(f"Ingestion started. Job ID: {payload['job_id']}")
        except Exception as exc:
            st.error(f"Failed to start ingestion: {exc}")

    if st.session_state["job_id"]:
        status_col, refresh_col = st.columns([4, 1])
        with refresh_col:
            do_refresh = st.button("Refresh Status")
        with status_col:
            st.write(f"Current Job: `{st.session_state['job_id']}`")

        if do_refresh or st.session_state["last_status"] is None:
            try:
                status = _fetch_status(st.session_state["job_id"])
                st.session_state["last_status"] = status
            except Exception as exc:
                st.error(f"Failed to fetch status: {exc}")

        if st.session_state["last_status"] is not None:
            status = st.session_state["last_status"]
            try:
                total_chunks = max(1, int(status.get("total_chunks", 0) or 1))
                processed_chunks = int(status.get("processed_chunks", 0) or 0)
                progress = min(1.0, processed_chunks / total_chunks)
                label = f"{status.get('stage', 'unknown')} | {status.get('message', '')}"
                st.progress(progress, text=label)
                st.write(
                    {
                        "document": status.get("document"),
                        "started_at": status.get("started_at"),
                        "updated_at": status.get("updated_at"),
                        "finished_at": status.get("finished_at"),
                        "error": status.get("error"),
                    }
                )
            except Exception as exc:
                st.error(f"Failed to render status: {exc}")

with st.container(border=True):
    st.subheader("Query")
    query_text = st.text_input("Ask a question about the ingested document")
    if st.button("Run Query", disabled=not query_text.strip()):
        try:
            result = _run_query(query_text.strip())
            st.session_state["last_answer"] = result
        except Exception as exc:
            st.error(f"Query failed: {exc}")

    if st.session_state["last_answer"]:
        result = st.session_state["last_answer"]
        st.metric("Latency (ms)", f"{result.get('latency_ms', 0):.2f}")
        st.markdown("### Answer")
        st.write(result.get("answer", ""))

        st.markdown("### Sources")
        for index, source in enumerate(result.get("sources", []), start=1):
            with st.expander(
                f"{index}. {source.get('document')} | "
                f"{source.get('section')} | pages {source.get('page_start')}-{source.get('page_end')}"
            ):
                st.caption(
                    f"Chunk ID: {source.get('chunk_id')} | "
                    f"Subsection: {source.get('subsection')} | "
                    f"Score: {source.get('score')}"
                )
                st.write(source.get("text", ""))

st.caption(f"Rendered at {datetime.now().isoformat(timespec='seconds')}")
