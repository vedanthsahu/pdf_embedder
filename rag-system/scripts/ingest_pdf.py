from __future__ import annotations

import argparse
import time
from pathlib import Path

import requests


def start_ingestion(base_url: str, pdf_path: Path) -> dict:
    with pdf_path.open("rb") as handle:
        files = {"file": (pdf_path.name, handle, "application/pdf")}
        response = requests.post(f"{base_url}/ingest", files=files, timeout=300)
    response.raise_for_status()
    return response.json()


def fetch_status(base_url: str, job_id: str) -> dict:
    response = requests.get(
        f"{base_url}/status",
        params={"job_id": job_id},
        timeout=60,
    )
    response.raise_for_status()
    return response.json()


def main() -> None:
    parser = argparse.ArgumentParser(description="Upload a PDF and monitor RAG ingestion.")
    parser.add_argument("pdf", type=Path, help="Path to PDF file")
    parser.add_argument(
        "--backend-url",
        default="http://localhost:8000",
        help="FastAPI backend base URL",
    )
    parser.add_argument(
        "--poll-interval",
        type=float,
        default=5.0,
        help="Status polling interval in seconds",
    )
    args = parser.parse_args()

    if not args.pdf.exists():
        raise FileNotFoundError(f"PDF does not exist: {args.pdf}")
    if args.pdf.suffix.lower() != ".pdf":
        raise ValueError("Input file must be a PDF.")

    payload = start_ingestion(args.backend_url.rstrip("/"), args.pdf)
    job_id = payload["job_id"]
    print(f"Started ingestion job: {job_id}")

    while True:
        status = fetch_status(args.backend_url.rstrip("/"), job_id)
        stage = status.get("stage")
        processed = status.get("processed_chunks", 0)
        total = status.get("total_chunks", 0)
        message = status.get("message", "")
        print(f"[{stage}] {processed}/{total} - {message}")

        if status.get("is_done"):
            if status.get("stage") == "failed":
                print(f"Job failed: {status.get('error')}")
            else:
                print("Job completed.")
            break
        time.sleep(max(0.5, args.poll_interval))


if __name__ == "__main__":
    main()
