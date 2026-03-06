from __future__ import annotations

import argparse
import json
import os
import sys
import time
from pathlib import Path

import requests
from fastapi.testclient import TestClient


def run_demo(
    pdf_path: Path,
    pdf_url: str,
    query: str,
    timeout_seconds: int,
    force_local_mock: bool,
) -> None:
    project_root = Path(__file__).resolve().parents[1]
    if str(project_root) not in sys.path:
        sys.path.insert(0, str(project_root))

    if force_local_mock:
        os.environ["VECTOR_STORE_BACKEND"] = "memory"
        os.environ["LLM_PROVIDER"] = "mock"
        os.environ["EMBEDDING_MODEL_NAME"] = "sentence-transformers/all-MiniLM-L6-v2"
        os.environ["RERANKER_MODEL_NAME"] = "cross-encoder/ms-marco-MiniLM-L-6-v2"
        os.environ["MILVUS_COLLECTION"] = "rag_chunks_demo"

    from backend.main import app  # Imported after env vars are set.

    pdf_path.parent.mkdir(parents=True, exist_ok=True)
    if not pdf_path.exists():
        response = requests.get(pdf_url, timeout=30)
        response.raise_for_status()
        pdf_path.write_bytes(response.content)

    print(f"PDF path: {pdf_path}")
    print(f"PDF bytes: {pdf_path.stat().st_size}")

    with TestClient(app) as client:
        health = client.get("/health")
        print("HEALTH:", health.status_code, health.json())

        with pdf_path.open("rb") as handle:
            ingest = client.post("/ingest", files={"file": (pdf_path.name, handle, "application/pdf")})
        ingest.raise_for_status()
        ingest_data = ingest.json()
        print("INGEST:", json.dumps(ingest_data, indent=2))

        job_id = ingest_data["job_id"]
        deadline = time.time() + timeout_seconds
        final_status: dict | None = None
        while time.time() < deadline:
            status_resp = client.get("/status", params={"job_id": job_id})
            status_resp.raise_for_status()
            status = status_resp.json()
            print(
                f"STATUS: stage={status.get('stage')} "
                f"processed={status.get('processed_chunks')}/{status.get('total_chunks')} "
                f"message={status.get('message')}"
            )
            final_status = status
            if status.get("is_done"):
                break
            time.sleep(1)

        if not final_status or not final_status.get("is_done"):
            raise TimeoutError(f"Ingestion did not complete within {timeout_seconds} seconds.")
        if final_status.get("stage") != "completed":
            raise RuntimeError(f"Ingestion failed: {final_status.get('error')}")
        print("FINAL_STATUS:", json.dumps(final_status, indent=2))

        query_resp = client.post("/query", json={"query": query})
        query_resp.raise_for_status()
        query_data = query_resp.json()
        print("QUERY:", json.dumps(query_data, indent=2))


def main() -> None:
    parser = argparse.ArgumentParser(description="Run a local end-to-end smoke test for the RAG API.")
    parser.add_argument(
        "--pdf-path",
        type=Path,
        default=Path("storage/demo.pdf"),
        help="Local path for demo PDF.",
    )
    parser.add_argument(
        "--pdf-url",
        default="https://www.w3.org/WAI/ER/tests/xhtml/testfiles/resources/pdf/dummy.pdf",
        help="Download URL for demo PDF if --pdf-path does not exist.",
    )
    parser.add_argument(
        "--query",
        default="What is this document about?",
        help="Demo query to execute after ingestion.",
    )
    parser.add_argument(
        "--timeout-seconds",
        type=int,
        default=300,
        help="Ingestion timeout for smoke test.",
    )
    parser.add_argument(
        "--force-local-mock",
        action="store_true",
        help="Override env and run with memory vector store + mock LLM.",
    )
    args = parser.parse_args()

    run_demo(
        pdf_path=args.pdf_path,
        pdf_url=args.pdf_url,
        query=args.query,
        timeout_seconds=args.timeout_seconds,
        force_local_mock=args.force_local_mock,
    )


if __name__ == "__main__":
    main()
