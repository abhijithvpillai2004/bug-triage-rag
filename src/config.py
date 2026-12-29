"""Central configuration for paths, target repository, and model settings."""

from pathlib import Path
import os
from dotenv import load_dotenv

PROJECT_ROOT = Path(__file__).resolve().parent.parent
load_dotenv(PROJECT_ROOT / ".env")

DATA_DIR = PROJECT_ROOT / "data"
DATA_DIR.mkdir(parents=True, exist_ok=True)

# Keep Hugging Face / PyTorch / Sentence-Transformers model caches on D: (inside project data dir)
CACHE_DIR = DATA_DIR / "cache"
os.environ.setdefault("HF_HOME", str(CACHE_DIR / "huggingface"))
os.environ.setdefault("SENTENCE_TRANSFORMERS_HOME", str(CACHE_DIR / "sentence_transformers"))
os.environ.setdefault("TORCH_HOME", str(CACHE_DIR / "torch"))

# Target open-source repository to index & evaluate against
TARGET_REPO = os.getenv("TARGET_REPO", "pallets/flask")
REPO_NAME = TARGET_REPO.split("/")[-1]
REPO_CLONE_DIR = DATA_DIR / "repos" / REPO_NAME
# Source subdirectory inside the target repo (adjust if you change TARGET_REPO)
DEFAULT_SOURCE_SUBDIR = "src"

# Generated datasets and artifacts
EVAL_DATASET_PATH = DATA_DIR / "eval_issues.json"
CHUNKS_FIXED_PATH = DATA_DIR / "chunks_fixed.jsonl"
CHUNKS_AST_PATH = DATA_DIR / "chunks_ast.jsonl"
INDEX_DIR = DATA_DIR / "indexes"
LLM_CACHE_PATH = DATA_DIR / "llm_cache.json"

# Retrieval & embedding defaults (free local CPU models)
EMBEDDING_MODEL = os.getenv("EMBEDDING_MODEL", "BAAI/bge-small-en-v1.5")
RERANKER_MODEL = os.getenv("RERANKER_MODEL", "cross-encoder/ms-marco-MiniLM-L-6-v2")

# API keys & LLM provider settings (loaded from .env, never hardcoded)
GITHUB_TOKEN = os.getenv("GITHUB_TOKEN", "").strip()
LLM_PROVIDER = os.getenv("LLM_PROVIDER", "groq").strip().lower()
GEMINI_API_KEY = os.getenv("GEMINI_API_KEY", "").strip()
GEMINI_MODEL = os.getenv("GEMINI_MODEL", "gemini-2.5-flash").strip()
GROQ_API_KEY = os.getenv("GROQ_API_KEY", "").strip()
GROQ_MODEL = os.getenv("GROQ_MODEL", "openai/gpt-oss-120b").strip()
