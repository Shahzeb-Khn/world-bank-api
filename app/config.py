import os
from pathlib import Path
from pydantic_settings import BaseSettings


class Settings(BaseSettings):
    # API Keys (openai is optional — text_query path skips Whisper)
    openai_api_key: str = ""
    gemini_api_key: str

    # Paths
    documents_dir: str = "data/documents"
    faiss_index_dir: str = "faiss_index"

    # Models
    embedding_model: str = "text-embedding-3-small"
    whisper_model: str = "whisper-1"
    gemini_model: str = "gemini-1.5-flash"

    # Chunking
    chunk_size: int = 500
    chunk_overlap: int = 50

    # Retrieval
    top_k: int = 5

    # Whisper language
    whisper_language: str = "ur"

    class Config:
        env_file = ".env"
        env_file_encoding = "utf-8"


settings = Settings()

# Ensure directories exist
Path(settings.documents_dir).mkdir(parents=True, exist_ok=True)
Path(settings.faiss_index_dir).mkdir(parents=True, exist_ok=True)
