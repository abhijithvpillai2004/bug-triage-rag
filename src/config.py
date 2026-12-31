"""Central configuration for paths, target repository, and model settings."""

from dataclasses import dataclass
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

# Target open-source repository to index & evaluate against (default: pallets/flask)
TARGET_REPO = os.getenv("TARGET_REPO", "pallets/flask")
REPO_NAME = TARGET_REPO.split("/")[-1]
REPO_CLONE_DIR = DATA_DIR / "repos" / REPO_NAME
# Source subdirectory inside the target repo (adjust if you change TARGET_REPO)
DEFAULT_SOURCE_SUBDIR = "src"

# Generated datasets and artifacts (default Flask paths preserved for backward compatibility)
EVAL_DATASET_PATH = DATA_DIR / "eval_issues.json"
CHUNKS_FIXED_PATH = DATA_DIR / "chunks_fixed.jsonl"
CHUNKS_AST_PATH = DATA_DIR / "chunks_ast.jsonl"
INDEX_DIR = DATA_DIR / "indexes"
LLM_CACHE_PATH = DATA_DIR / "llm_cache.json"


@dataclass(frozen=True)
class RepoPaths:
    repo_slug: str
    repo_name: str
    repo_dir: Path
    data_dir: Path
    eval_path: Path
    chunks_fixed_path: Path
    chunks_ast_path: Path
    index_dir: Path
    retrieval_eval_path: Path
    triage_eval_path: Path


def get_repo_paths(repo_slug: str = TARGET_REPO) -> RepoPaths:
    """Resolve data/index/eval paths for any GitHub repo slug (keeps legacy paths for flask)."""
    import json

    name = repo_slug.split("/")[-1]
    repo_dir = DATA_DIR / "repos" / name
    if name == "flask":
        return RepoPaths(
            repo_slug=repo_slug,
            repo_name=name,
            repo_dir=repo_dir,
            data_dir=DATA_DIR,
            eval_path=EVAL_DATASET_PATH,
            chunks_fixed_path=CHUNKS_FIXED_PATH,
            chunks_ast_path=CHUNKS_AST_PATH,
            index_dir=INDEX_DIR,
            retrieval_eval_path=DATA_DIR / "retrieval_eval.json",
            triage_eval_path=DATA_DIR / "triage_eval.json",
        )
    proj_dir = DATA_DIR / "projects" / name
    meta_path = proj_dir / "repo_meta.json"
    if meta_path.exists():
        try:
            meta = json.loads(meta_path.read_text(encoding="utf-8"))
            if meta.get("repo_dir"):
                repo_dir = Path(meta["repo_dir"])
        except json.JSONDecodeError:
            pass
    return RepoPaths(
        repo_slug=repo_slug,
        repo_name=name,
        repo_dir=repo_dir,
        data_dir=proj_dir,
        eval_path=proj_dir / "eval_issues.json",
        chunks_fixed_path=proj_dir / "chunks_fixed.jsonl",
        chunks_ast_path=proj_dir / "chunks_ast.jsonl",
        index_dir=proj_dir / "indexes",
        retrieval_eval_path=proj_dir / "retrieval_eval.json",
        triage_eval_path=proj_dir / "triage_eval.json",
    )


def list_configured_repos() -> list[str]:
    """Return all indexed repos (built-in Flask + any indexed folder under data/projects/)."""
    import json

    found: list[str] = []
    if (DATA_DIR / "repos" / "flask").exists() and INDEX_DIR.exists():
        found.append("pallets/flask")

    projects_root = DATA_DIR / "projects"
    if projects_root.exists():
        for proj_dir in sorted(projects_root.iterdir()):
            if not proj_dir.is_dir() or not (proj_dir / "indexes").exists():
                continue
            slug = f"tox-dev/{proj_dir.name}" if proj_dir.name == "tox" else proj_dir.name
            meta_path = proj_dir / "repo_meta.json"
            if meta_path.exists():
                try:
                    meta = json.loads(meta_path.read_text(encoding="utf-8"))
                    slug = meta.get("repo_slug") or slug
                except json.JSONDecodeError:
                    pass
            if slug not in found:
                found.append(slug)

    return found or [TARGET_REPO]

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
