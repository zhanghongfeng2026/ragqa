from __future__ import annotations

import os
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
DATA_DIR = ROOT / "data"
DOCS_DIR = DATA_DIR / "docs"
INDEX_DIR = DATA_DIR / "index"
MODELS_DIR = ROOT / "models"


def _load_dotenv(path: Path) -> None:
    if not path.exists():
        return
    for line in path.read_text(encoding="utf-8").splitlines():
        line = line.strip()
        if not line or line.startswith("#") or "=" not in line:
            continue
        key, value = line.split("=", 1)
        os.environ.setdefault(key.strip(), value.strip().strip('"').strip("'"))


_load_dotenv(ROOT / ".env")

SUPPORTED_SUFFIXES = {".txt", ".md", ".pdf", ".docx"}
CHUNK_SIZE = int(os.getenv("RAG_CHUNK_SIZE", "320"))
CHUNK_OVERLAP = int(os.getenv("RAG_CHUNK_OVERLAP", "60"))
TOP_K = int(os.getenv("RAG_TOP_K", "5"))

EMBED_MODEL_PATH = Path(os.getenv("RAG_EMBED_MODEL", str(MODELS_DIR / "bge-small-zh-v1.5")))
LOCAL_MODEL_PATH = Path(os.getenv("RAG_LOCAL_MODEL", str(MODELS_DIR / "Qwen2.5-1.5B-Instruct")))
MAX_NEW_TOKENS = int(os.getenv("RAG_MAX_NEW_TOKENS", "256"))

LLM_BACKEND = os.getenv("RAG_LLM_BACKEND", "auto").strip().lower()
OPENAI_BASE_URL = os.getenv("RAG_OPENAI_BASE_URL", "https://api.deepseek.com/v1").rstrip("/")
OPENAI_API_KEY = os.getenv("RAG_OPENAI_API_KEY", "").strip()
OPENAI_MODEL = os.getenv("RAG_OPENAI_MODEL", "deepseek-chat")

HOST = os.getenv("RAG_HOST", "127.0.0.1")
PORT = int(os.getenv("RAG_PORT", "8000"))
