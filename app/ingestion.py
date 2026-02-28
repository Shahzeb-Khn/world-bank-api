import logging
import os
from pathlib import Path
from typing import List

import openai
import pdfplumber
from docx import Document as DocxDocument
from watchdog.events import FileSystemEventHandler, FileSystemEvent
from watchdog.observers import Observer

from app.config import settings
from app.utils import compute_file_hash, recursive_text_splitter
from app.vector_store import vector_store

logger = logging.getLogger(__name__)

SUPPORTED_EXTENSIONS = {".pdf", ".docx", ".txt"}

openai_client = openai.OpenAI(api_key=settings.openai_api_key)


# ──────────────────────────────────────────────
#  Text extraction helpers
# ──────────────────────────────────────────────

def extract_text_from_pdf(file_path: str) -> str:
    text_parts = []
    with pdfplumber.open(file_path) as pdf:
        for page in pdf.pages:
            page_text = page.extract_text()
            if page_text:
                text_parts.append(page_text)
    return "\n".join(text_parts)


def extract_text_from_docx(file_path: str) -> str:
    doc = DocxDocument(file_path)
    return "\n".join(p.text for p in doc.paragraphs if p.text.strip())


def extract_text_from_txt(file_path: str) -> str:
    with open(file_path, "r", encoding="utf-8", errors="ignore") as f:
        return f.read()


def extract_text(file_path: str) -> str:
    ext = Path(file_path).suffix.lower()
    if ext == ".pdf":
        return extract_text_from_pdf(file_path)
    elif ext == ".docx":
        return extract_text_from_docx(file_path)
    elif ext == ".txt":
        return extract_text_from_txt(file_path)
    else:
        raise ValueError(f"Unsupported file type: {ext}")


# ──────────────────────────────────────────────
#  Embedding helper
# ──────────────────────────────────────────────

def get_embeddings(texts: List[str]) -> List[List[float]]:
    """Batch-embed texts using OpenAI embeddings API."""
    if not texts:
        return []
    response = openai_client.embeddings.create(
        model=settings.embedding_model,
        input=texts,
    )
    return [item.embedding for item in response.data]


def get_single_embedding(text: str) -> List[float]:
    return get_embeddings([text])[0]


# ──────────────────────────────────────────────
#  Core ingestion logic
# ──────────────────────────────────────────────

def ingest_file(file_path: str) -> int:
    """
    Process a single file: extract → chunk → embed → upsert into FAISS.
    Returns number of chunks added, or 0 if already indexed.
    """
    path = Path(file_path)
    if path.suffix.lower() not in SUPPORTED_EXTENSIONS:
        logger.warning(f"Skipping unsupported file: {file_path}")
        return 0

    file_hash = compute_file_hash(file_path)

    if vector_store.is_file_indexed(file_hash):
        logger.info(f"Already indexed (hash match): {file_path}")
        return 0

    logger.info(f"Ingesting: {file_path}")
    raw_text = extract_text(file_path)
    if not raw_text.strip():
        logger.warning(f"Empty text extracted from: {file_path}")
        return 0

    chunks = recursive_text_splitter(
        raw_text,
        chunk_size=settings.chunk_size,
        overlap=settings.chunk_overlap,
    )
    logger.info(f"  → {len(chunks)} chunks created")

    # Batch embed
    embeddings = get_embeddings(chunks)

    metadatas = [
        {"text": chunk, "source": path.name, "file_path": file_path}
        for chunk in chunks
    ]

    vector_store.add(embeddings, metadatas)
    vector_store.register_file_hash(file_path, file_hash)
    logger.info(f"  → Indexed {len(chunks)} chunks from {path.name}")
    return len(chunks)


def ingest_directory(directory: str) -> int:
    """Scan and ingest all supported files in a directory."""
    total = 0
    for root, _, files in os.walk(directory):
        for fname in files:
            fpath = os.path.join(root, fname)
            try:
                total += ingest_file(fpath)
            except Exception as e:
                logger.error(f"Error ingesting {fpath}: {e}")
    return total


# ──────────────────────────────────────────────
#  Watchdog file watcher
# ──────────────────────────────────────────────

class DocumentEventHandler(FileSystemEventHandler):
    def on_created(self, event: FileSystemEvent):
        if not event.is_directory:
            try:
                ingest_file(event.src_path)
            except Exception as e:
                logger.error(f"Watcher error on new file {event.src_path}: {e}")

    def on_modified(self, event: FileSystemEvent):
        if not event.is_directory:
            try:
                ingest_file(event.src_path)
            except Exception as e:
                logger.error(f"Watcher error on modified file {event.src_path}: {e}")


def start_watcher(directory: str) -> Observer:
    """Start a watchdog observer on the documents directory."""
    Path(directory).mkdir(parents=True, exist_ok=True)
    handler = DocumentEventHandler()
    observer = Observer()
    observer.schedule(handler, path=directory, recursive=True)
    observer.start()
    logger.info(f"Watching for new documents in: {directory}")
    return observer
