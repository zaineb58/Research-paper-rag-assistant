from __future__ import annotations

import os
from dataclasses import dataclass

from dotenv import load_dotenv

load_dotenv()


@dataclass(frozen=True)
class AppConfig:
    random_seed: int = int(os.getenv("RANDOM_SEED", "42"))
    chunk_size: int = 900
    chunk_overlap: int = 150
    top_k: int = 5
    max_distance: float = 0.55
    persist_directory: str = os.getenv("CHROMA_PERSIST_DIR", "data/chroma")
    embedding_model: str = os.getenv(
        "EMBEDDING_MODEL", "sentence-transformers/all-MiniLM-L6-v2"
    )
    ollama_url: str = os.getenv("OLLAMA_BASE_URL", "http://localhost:11434")
    ollama_model: str = os.getenv("OLLAMA_MODEL", "llama3.2")
