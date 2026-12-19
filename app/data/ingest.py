"""Controlled document ingestion (Section 9.1).

Only files listed in documents/_catalog.yaml are ingested; each must declare a classification.
validate -> extract -> chunk (structure-aware) -> embed locally -> store with access metadata."""
from __future__ import annotations

import hashlib
import logging
from pathlib import Path

import yaml

from app.core.config import get_settings
from app.core.errors import ValidationFailed
from app.data.vector_store import get_vector_store
from app.governance import audit
from app.models.gateway import get_gateway

log = logging.getLogger("ingest")
ALLOWED_TYPES = {".md", ".txt", ".pdf"}
MAX_FILE_BYTES = 10 * 1024 * 1024


def load_catalog(documents_dir: Path) -> list[dict]:
    with open(documents_dir / "_catalog.yaml", encoding="utf-8") as f:
        return yaml.safe_load(f)["documents"]


def extract_text(path: Path) -> list[tuple[int, str]]:
    """Return [(page_number, text)]. Markdown/text files are a single 'page'."""
    if path.suffix.lower() == ".pdf":
        from pypdf import PdfReader
        return [(i + 1, p.extract_text() or "") for i, p in enumerate(PdfReader(str(path)).pages)]
    return [(1, path.read_text(encoding="utf-8"))]


def chunk_text(text: str, size: int, overlap: int) -> list[tuple[str, str]]:
    """Structure-aware chunking: split on markdown headings/paragraphs, pack up to `size` chars.
    Returns [(section_heading, chunk_text)]."""
    chunks: list[tuple[str, str]] = []
    section = ""
    buf = ""
    for para in [p.strip() for p in text.split("\n\n") if p.strip()]:
        if para.startswith("#"):
            if buf:
                chunks.append((section, buf))
                buf = ""
            section = para.lstrip("#").strip().splitlines()[0]
            para_rest = "\n".join(para.splitlines()[1:]).strip()
            if not para_rest:
                continue
            para = para_rest
        if len(buf) + len(para) + 2 > size and buf:
            chunks.append((section, buf))
            buf = buf[-overlap:] + "\n\n" + para if overlap else para
        else:
            buf = f"{buf}\n\n{para}" if buf else para
    if buf:
        chunks.append((section, buf))
    return chunks


def ingest_all(reset: bool = True) -> dict:
    s = get_settings()
    store = get_vector_store()
    gw = get_gateway()
    embed_model = s.embedding["model"]
    if reset or store.indexed_model() != embed_model:
        store.reset(embed_model)

    catalog = load_catalog(s.documents_dir)
    summary = {"documents": 0, "chunks": 0, "skipped": []}
    for entry in catalog:
        path = s.documents_dir / entry["file"]
        try:
            _validate_file(path, entry)
        except ValidationFailed as e:
            summary["skipped"].append({"file": entry["file"], "reason": str(e)})
            audit.record("ingestion", "document_rejected", {"file": entry["file"], "reason": str(e)})
            continue

        file_hash = hashlib.sha256(path.read_bytes()).hexdigest()[:16]
        ids, texts, metas = [], [], []
        for page, page_text in extract_text(path):
            for idx, (section, chunk) in enumerate(chunk_text(page_text, s.retrieval["chunk_size"], s.retrieval["chunk_overlap"])):
                ids.append(f"{entry['id']}:p{page}:c{idx}")
                # Prefix the title/section so the embedding carries context.
                texts.append(f"{entry['title']} — {section}\n{chunk}" if section else f"{entry['title']}\n{chunk}")
                metas.append({
                    "doc_id": entry["id"], "title": entry["title"], "file": entry["file"],
                    "version": file_hash, "page": page, "section": section or "",
                    "classification": entry["classification"],
                    "classification_rank": s.clearance_rank(entry["classification"]),
                })
        if not ids:
            continue
        vectors = gw.embed(texts, caller="ingestion")
        store.delete_document(entry["id"])           # re-index cleanly on update
        store.add(ids, vectors, texts, metas)
        summary["documents"] += 1
        summary["chunks"] += len(ids)
        audit.record("ingestion", "document_indexed", {"doc_id": entry["id"], "version": file_hash, "chunks": len(ids),
                                                       "classification": entry["classification"]})
        log.info("indexed %s (%d chunks)", entry["id"], len(ids))
    return summary


def _validate_file(path: Path, entry: dict) -> None:
    s = get_settings()
    if not path.exists():
        raise ValidationFailed("file not found")
    if path.suffix.lower() not in ALLOWED_TYPES:
        raise ValidationFailed(f"file type {path.suffix} not allowed")
    if path.stat().st_size > MAX_FILE_BYTES:
        raise ValidationFailed("file too large")
    if entry.get("classification") not in s.policies["classification_levels"]:
        raise ValidationFailed("missing or unknown classification")
