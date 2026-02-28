import json
import os
from pathlib import Path
from typing import List, Dict, Any

import faiss
import numpy as np

from app.config import settings


METADATA_FILE = Path(settings.faiss_index_dir) / "metadata.json"
INDEX_FILE = Path(settings.faiss_index_dir) / "index.faiss"
HASHES_FILE = Path(settings.faiss_index_dir) / "hashes.json"

# Embedding dimension for text-embedding-3-small
EMBEDDING_DIM = 1536


class VectorStore:
    def __init__(self):
        self.index: faiss.IndexFlatL2 = None
        self.metadata: List[Dict[str, Any]] = []
        self.hashes: Dict[str, str] = {}  # file_path -> sha256
        self._load()

    def _load(self):
        """Load existing FAISS index and metadata from disk, or create fresh ones."""
        if INDEX_FILE.exists() and METADATA_FILE.exists():
            self.index = faiss.read_index(str(INDEX_FILE))
            with open(METADATA_FILE, "r", encoding="utf-8") as f:
                self.metadata = json.load(f)
        else:
            self.index = faiss.IndexFlatL2(EMBEDDING_DIM)
            self.metadata = []

        if HASHES_FILE.exists():
            with open(HASHES_FILE, "r", encoding="utf-8") as f:
                self.hashes = json.load(f)
        else:
            self.hashes = {}

    def add(self, embeddings: List[List[float]], metadatas: List[Dict[str, Any]]):
        """Add embeddings and their metadata to the index."""
        if not embeddings:
            return
        vectors = np.array(embeddings, dtype="float32")
        self.index.add(vectors)
        self.metadata.extend(metadatas)
        self.save()

    def search(
        self, query_embedding: List[float], top_k: int = 5
    ) -> List[Dict[str, Any]]:
        """Search for top_k nearest chunks."""
        if self.index.ntotal == 0:
            return []
        vector = np.array([query_embedding], dtype="float32")
        distances, indices = self.index.search(vector, min(top_k, self.index.ntotal))
        results = []
        for dist, idx in zip(distances[0], indices[0]):
            if idx < len(self.metadata):
                results.append(
                    {**self.metadata[idx], "score": float(dist)}
                )
        return results

    def is_file_indexed(self, file_hash: str) -> bool:
        return file_hash in self.hashes.values()

    def register_file_hash(self, file_path: str, file_hash: str):
        self.hashes[file_path] = file_hash
        self._save_hashes()

    def save(self):
        faiss.write_index(self.index, str(INDEX_FILE))
        with open(METADATA_FILE, "w", encoding="utf-8") as f:
            json.dump(self.metadata, f, ensure_ascii=False, indent=2)
        self._save_hashes()

    def _save_hashes(self):
        with open(HASHES_FILE, "w", encoding="utf-8") as f:
            json.dump(self.hashes, f, ensure_ascii=False, indent=2)

    @property
    def total_chunks(self) -> int:
        return self.index.ntotal


# Singleton instance
vector_store = VectorStore()
