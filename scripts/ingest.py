"""Index the approved documents into the local vector store.  Usage: python -m scripts.ingest"""
import json

from app.core.logging import setup_logging
from app.data.db import init_db
from app.data.ingest import ingest_all

if __name__ == "__main__":
    setup_logging()
    init_db()
    print(json.dumps(ingest_all(reset=True), indent=2))
