from __future__ import annotations

import os
from pathlib import Path

from dotenv import load_dotenv

PROJECT_ROOT = Path(__file__).resolve().parent.parent
DATA_DIR = PROJECT_ROOT / "data"
_DEFAULT_POLICIES_DIR = DATA_DIR / "policies"
POLICIES_DIR = (
    _DEFAULT_POLICIES_DIR
    if _DEFAULT_POLICIES_DIR.exists() and list(_DEFAULT_POLICIES_DIR.glob("*.pdf"))
    else PROJECT_ROOT
)
INDEX_DIR = DATA_DIR / "index"

CHUNKS_PATH = INDEX_DIR / "chunks.json"
PARENTS_PATH = INDEX_DIR / "parents.json"
BENEFIT_TABLES_PATH = INDEX_DIR / "benefit_tables.jsonl"
EMBEDDINGS_PATH = INDEX_DIR / "embeddings.npz"
PARENT_EMBEDDINGS_PATH = INDEX_DIR / "parent_embeddings.npz"
MANIFEST_PATH = INDEX_DIR / "manifest.json"

DEFAULT_CHAT_MODEL = "gemini-3.5-flash"
DEFAULT_EMBED_MODEL = "gemini-embedding-001"

CHUNK_MAX_CHARS = 1100
CHUNK_OVERLAP_CHARS = 180
EMBED_BATCH_SIZE = 80


def load_env() -> None:
    """Load environment variables from project .env file if present."""
    env_path = PROJECT_ROOT / ".env"
    if env_path.exists():
        load_dotenv(env_path, override=False)
    else:
        load_dotenv(override=False)


def get_gemini_api_key(override_key: str | None = None) -> str:
    """Return Gemini API key from explicit override or environment."""
    if override_key and override_key.strip():
        return override_key.strip()
    load_env()
    return (
        os.getenv("GEMINI_API_KEY", "").strip()
        or os.getenv("GOOGLE_API_KEY", "").strip()
    )


def get_chat_model(override_model: str | None = None) -> str:
    if override_model and override_model.strip():
        return override_model.strip()
    load_env()
    return os.getenv("GEMINI_CHAT_MODEL", DEFAULT_CHAT_MODEL).strip() or DEFAULT_CHAT_MODEL


def get_embed_model(override_model: str | None = None) -> str:
    if override_model and override_model.strip():
        return override_model.strip()
    load_env()
    return os.getenv("GEMINI_EMBED_MODEL", DEFAULT_EMBED_MODEL).strip() or DEFAULT_EMBED_MODEL
