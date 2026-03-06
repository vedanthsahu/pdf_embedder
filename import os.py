import os
from pathlib import Path

PROJECT_STRUCTURE = {
    "rag-system": {
        "backend": {
            "main.py": "",
            "config.py": "",
            "dependencies.py": "",
            "ingestion": {
                "parser.py": "",
                "semantic_chunker.py": "",
                "late_chunk_embedder.py": "",
                "pipeline.py": ""
            },
            "retrieval": {
                "hybrid_search.py": "",
                "reranker.py": "",
                "retriever.py": ""
            },
            "llm": {
                "generator.py": ""
            },
            "db": {
                "milvus_client.py": ""
            },
            "models": {
                "schemas.py": ""
            }
        },
        "frontend": {
            "app.py": ""
        },
        "scripts": {
            "ingest_pdf.py": ""
        },
        "requirements.txt": "",
        "docker-compose.yml": ""
    }
}


def create_structure(base_path: Path, structure: dict):
    """
    Recursively create directories and files from dictionary structure.
    """
    for name, content in structure.items():
        path = base_path / name

        if isinstance(content, dict):
            path.mkdir(parents=True, exist_ok=True)
            create_structure(path, content)
        else:
            path.parent.mkdir(parents=True, exist_ok=True)
            if not path.exists():
                with open(path, "w", encoding="utf-8") as f:
                    f.write(content)


def main():
    base_dir = Path.cwd()
    create_structure(base_dir, PROJECT_STRUCTURE)
    print("Project structure created successfully.")


if __name__ == "__main__":
    main()