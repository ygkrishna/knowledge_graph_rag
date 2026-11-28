"""Central configuration. Every setting is read from .env in this folder and is required (no defaults in code)."""
import json
import os
import warnings
from pathlib import Path

from dotenv import load_dotenv

ROOT = Path(__file__).resolve().parent
ENV_FILE = ROOT / ".env"
if not ENV_FILE.exists():
    raise RuntimeError(f"Settings file not found: {ENV_FILE}. Copy .env.example to .env and fill it in.")
load_dotenv(ENV_FILE, override=True)  # .env is the single source of truth, even over shell variables


def require(name: str) -> str:
    value = os.getenv(name)
    if value is None or not value.strip():
        raise RuntimeError(f"Missing required setting '{name}' in {ENV_FILE}")
    return value.strip().strip('"').strip("'")


def require_int(name: str) -> int:
    try:
        return int(require(name))
    except ValueError:
        raise RuntimeError(f"Setting '{name}' in {ENV_FILE} must be an integer")


def require_path(name: str) -> Path:
    """Relative paths are resolved from this folder."""
    p = Path(require(name))
    return p if p.is_absolute() else ROOT / p


# --- Index folders ---
ACTIVE_STORE_FILE = ROOT / ".active_store"


def _pick_store() -> Path:
    """GRAPHRAG_STORE env var > the index built most recently (.active_store) > ./store"""
    name = os.getenv("GRAPHRAG_STORE")
    if not name and ACTIVE_STORE_FILE.exists():
        name = ACTIVE_STORE_FILE.read_text("utf-8").strip()
    p = Path(name) if name else Path("store")
    return p if p.is_absolute() else ROOT / p


STORE = _pick_store()


def list_stores() -> list:
    """All built indexes: folders next to this file named store* that contain graph.json."""
    return sorted(p for p in ROOT.glob("store*") if (p / "graph.json").exists())


CHROMA_DIR = STORE / "chroma"
IMAGES_DIR = STORE / "images"
TABLES_DIR = STORE / "tables"
CACHE_DIR = STORE / "cache"
EXPORT_DIR = STORE / "export"
GRAPH_PATH = STORE / "graph.json"
CYPHER_PATH = EXPORT_DIR / "graph.cypher"

ITEMS_COLLECTION = "book_items"
CONCEPTS_COLLECTION = "concepts"

# --- LLM (OpenAI API) ---
OPENAI_API_KEY = require("OPENAI_API_KEY")
OPENAI_MODEL = require("OPENAI_MODEL")          # must support image input and JSON mode
OPENAI_TIMEOUT = require_int("OPENAI_TIMEOUT")
OPENAI_MAX_RETRIES = require_int("OPENAI_MAX_RETRIES")

# --- Embeddings / reranker (local folders only; nothing is fetched from Hugging Face) ---
os.environ["HF_HUB_OFFLINE"] = "1"
os.environ["TRANSFORMERS_OFFLINE"] = "1"


def _local_model(env_name: str) -> str:
    path = require_path(env_name)
    if not (path / "config.json").exists():
        raise FileNotFoundError(f"{env_name} folder not found or incomplete: {path}")
    return str(path)


EMBED_MODEL = _local_model("EMBED_MODEL")


def _local_reranker() -> str | None:
    """Return the cross-encoder folder, or None (cosine reranking) if it is not a real cross-encoder."""
    path = require_path("RERANK_MODEL")
    cfg = path / "config.json"
    if not cfg.exists():
        warnings.warn(f"Reranker folder not found: {path}. Using embedding-cosine reranking.")
        return None
    archs = json.loads(cfg.read_text("utf-8")).get("architectures") or []
    if not any(a.endswith("ForSequenceClassification") for a in archs):
        warnings.warn(f"{path} is not a cross-encoder (architecture {archs}, no scoring head). "
                      "Download cross-encoder/ms-marco-MiniLM-L6-v2. Using embedding-cosine reranking.")
        return None
    return str(path)


RERANK_MODEL = _local_reranker()
QUERY_PREFIX = "Represent this sentence for searching relevant passages: "

# --- Chunking / retrieval ---
CHUNK_WORDS = require_int("CHUNK_WORDS")
CHUNK_OVERLAP_WORDS = require_int("CHUNK_OVERLAP_WORDS")
TOP_K = require_int("RAG_TOP_K")
TOP_N = require_int("RAG_TOP_N")

# Front-matter sections that carry no technical content.
SKIP_SECTIONS = {"table of contents", "summary of changes", "acknowledgments", "preface"}

for _d in (STORE, IMAGES_DIR, TABLES_DIR, CACHE_DIR, EXPORT_DIR):
    _d.mkdir(parents=True, exist_ok=True)
