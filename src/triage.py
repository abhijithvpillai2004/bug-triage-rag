"""Day 5: Provider-agnostic LLM bug triage generator with strict JSON schema & disk cache.

Supports:
  - Groq free tier (default: llama-3.3-70b-versatile)
  - Gemini API free tier (optional: gemini-2.5-flash)

Every response is cached on disk in data/llm_cache.json so re-running demos or
evaluations never burns extra free-tier quota.

Example:
    python -m src.triage --issue-number 5916
    python -m src.triage --query "Flask CLI fails when loading factory with arguments"
"""

from __future__ import annotations

import argparse
import hashlib
import json
import re
import sys
import time
from pathlib import Path
from typing import Any, Literal

from pydantic import BaseModel, Field, ValidationError

from src.config import (
    EVAL_DATASET_PATH,
    GEMINI_API_KEY,
    GEMINI_MODEL,
    GROQ_API_KEY,
    GROQ_MODEL,
    LLM_CACHE_PATH,
    LLM_PROVIDER,
)
from src.retrieval import CodeRetriever, RetrievedChunk


class CodeCitation(BaseModel):
    file_path: str = Field(..., description="Relative repo path exactly as shown in context, e.g. src/flask/app.py")
    symbol_name: str = Field(default="", description="Function, method, or class name")
    start_line: int = Field(..., ge=1, description="Start line number inside the file")
    end_line: int = Field(..., ge=1, description="End line number inside the file")
    quote: str = Field(..., description="Exact verbatim snippet (1-6 lines) copied from the provided code context")


class TriageReport(BaseModel):
    suspected_files: list[str] = Field(..., description="Up to 3 most likely affected files, ordered most likely first")
    root_cause_hypothesis: str = Field(..., description="Clear 2-4 sentence explanation of the likely bug mechanism")
    suggested_fix_direction: str = Field(..., description="Concrete next step or change to investigate")
    confidence: Literal["high", "medium", "low"] = Field(..., description="Confidence in the diagnosis")
    citations: list[CodeCitation] = Field(default_factory=list, description="Exact verbatim code citations supporting the hypothesis")


SYSTEM_PROMPT = """You are a senior Python engineer triaging a bug report against a codebase.
Return ONLY a single valid JSON object matching this exact schema:
{
  "suspected_files": ["src/flask/example.py"],
  "root_cause_hypothesis": "Concise 2-4 sentence explanation.",
  "suggested_fix_direction": "Concrete fix direction.",
  "confidence": "high" | "medium" | "low",
  "citations": [
    {
      "file_path": "src/flask/example.py",
      "symbol_name": "ClassName.method_name",
      "start_line": 10,
      "end_line": 20,
      "quote": "exact verbatim code copied from the provided snippet"
    }
  ]
}
Strict grounding rules:
- Use ONLY files, line numbers, and code snippets explicitly provided in the prompt when RAG context is given.
- Every `quote` MUST be copied verbatim from the provided code (no paraphrasing, no ellipses).
- Keep `suspected_files` ordered from most likely to least likely (max 3 files).
- If the provided code does not contain enough evidence, set `confidence` to "low" and explain why.
- Output raw JSON only (no markdown fences, no extra prose)."""


def _load_cache(cache_path: Path) -> dict[str, Any]:
    if not cache_path.exists():
        return {}
    try:
        return json.loads(cache_path.read_text(encoding="utf-8"))
    except json.JSONDecodeError:
        return {}


def _save_cache(cache_path: Path, cache: dict[str, Any]) -> None:
    cache_path.parent.mkdir(parents=True, exist_ok=True)
    cache_path.write_text(json.dumps(cache, indent=2, ensure_ascii=False), encoding="utf-8")


def _cache_key(
    provider: str,
    model: str,
    use_rag: bool,
    query: str,
    chunk_ids: list[str],
    repo_slug: str = "pallets/flask",
) -> str:
    payload_dict: dict[str, Any] = {
        "provider": provider,
        "model": model,
        "use_rag": use_rag,
        "query": query.strip(),
        "chunk_ids": chunk_ids,
    }
    # Preserve existing Flask cache hashes while scoping other repos separately
    if repo_slug != "pallets/flask":
        payload_dict["repo"] = repo_slug
    payload = json.dumps(payload_dict, sort_keys=True)
    return hashlib.sha256(payload.encode("utf-8")).hexdigest()[:24]


def _extract_json_object(raw_text: str) -> dict[str, Any]:
    """Parse JSON safely even if a model wraps output in markdown code fences."""
    text = raw_text.strip()
    if text.startswith("```"):
        text = re.sub(r"^```(?:json)?\s*", "", text, flags=re.IGNORECASE)
        text = re.sub(r"\s*```$", "", text)
    try:
        return json.loads(text)
    except json.JSONDecodeError:
        start = text.find("{")
        end = text.rfind("}")
        if start != -1 and end != -1 and end > start:
            return json.loads(text[start : end + 1])
        raise


def format_chunks_for_prompt(chunks: list[RetrievedChunk], max_chars_per_chunk: int = 2000) -> str:
    blocks: list[str] = []
    for i, c in enumerate(chunks, start=1):
        snippet = c.text[:max_chars_per_chunk]
        blocks.append(
            f"--- RETRIEVED SNIPPET {i} | file={c.file_path} | symbol={c.symbol_name} "
            f"| lines={c.start_line}-{c.end_line} ---\n{snippet}"
        )
    return "\n\n".join(blocks)


def build_user_prompt(
    query: str,
    chunks: list[RetrievedChunk] | None,
    use_rag: bool,
    repo_slug: str = "pallets/flask",
) -> str:
    trimmed_query = query.strip()[:2500]
    repo_name = repo_slug.split("/")[-1]
    if not use_rag or not chunks:
        return (
            f"Bug Report:\n{trimmed_query}\n\n"
            f"No repository source snippets were provided. Based only on your general knowledge of "
            f"the `{repo_slug}` codebase, predict up to 3 likely affected file paths under `src/{repo_name}/`, "
            "give a hypothesis, and provide any citations you believe are relevant."
        )
    context = format_chunks_for_prompt(chunks)
    return (
        f"Bug Report:\n{trimmed_query}\n\n"
        f"Retrieved Code Context (from `{repo_slug}`):\n{context}\n\n"
        "Analyze the bug report against ONLY the retrieved snippets above and return the JSON triage report."
    )


def _call_groq(user_prompt: str, model: str, max_retries: int = 3) -> tuple[str, dict[str, int]]:
    if not GROQ_API_KEY:
        raise RuntimeError(
            "GROQ_API_KEY is missing. Copy .env.example to .env and add your free Groq key."
        )
    from groq import Groq

    client = Groq(api_key=GROQ_API_KEY)
    last_err: Exception | None = None

    for attempt in range(1, max_retries + 1):
        try:
            completion = client.chat.completions.create(
                model=model,
                messages=[
                    {"role": "system", "content": SYSTEM_PROMPT},
                    {"role": "user", "content": user_prompt},
                ],
                response_format={"type": "json_object"},
                temperature=0.1,
                max_completion_tokens=3000,
            )
            content = completion.choices[0].message.content or "{}"
            usage = completion.usage
            token_info = {
                "prompt_tokens": int(getattr(usage, "prompt_tokens", 0) or 0),
                "completion_tokens": int(getattr(usage, "completion_tokens", 0) or 0),
                "total_tokens": int(getattr(usage, "total_tokens", 0) or 0),
            }
            return content, token_info
        except Exception as exc:  # noqa: BLE001
            last_err = exc
            msg = str(exc).lower()
            if ("429" in msg or "rate" in msg) and attempt < max_retries:
                wait_s = 3 * attempt
                print(f"[RATE LIMIT] Groq 429 hit — retrying in {wait_s}s ({attempt}/{max_retries})...")
                time.sleep(wait_s)
                continue
            raise

    raise RuntimeError(f"Groq API call failed after {max_retries} retries: {last_err}")


def _call_gemini(user_prompt: str, model: str, max_retries: int = 3) -> tuple[str, dict[str, int]]:
    if not GEMINI_API_KEY:
        raise RuntimeError(
            "GEMINI_API_KEY is missing. Copy .env.example to .env and add your free Gemini key."
        )
    from google import genai
    from google.genai import types

    client = genai.Client(api_key=GEMINI_API_KEY)
    last_err: Exception | None = None

    for attempt in range(1, max_retries + 1):
        try:
            resp = client.models.generate_content(
                model=model,
                contents=user_prompt,
                config=types.GenerateContentConfig(
                    system_instruction=SYSTEM_PROMPT,
                    response_mime_type="application/json",
                    temperature=0.1,
                    max_output_tokens=900,
                ),
            )
            content = resp.text or "{}"
            meta = getattr(resp, "usage_metadata", None)
            token_info = {
                "prompt_tokens": int(getattr(meta, "prompt_token_count", 0) or 0),
                "completion_tokens": int(getattr(meta, "candidates_token_count", 0) or 0),
                "total_tokens": int(getattr(meta, "total_token_count", 0) or 0),
            }
            return content, token_info
        except Exception as exc:  # noqa: BLE001
            last_err = exc
            msg = str(exc).lower()
            if ("429" in msg or "quota" in msg or "resource_exhausted" in msg) and attempt < max_retries:
                wait_s = 4 * attempt
                print(f"[RATE LIMIT] Gemini 429 hit — retrying in {wait_s}s ({attempt}/{max_retries})...")
                time.sleep(wait_s)
                continue
            raise

    raise RuntimeError(f"Gemini API call failed after {max_retries} retries: {last_err}")


def resolve_provider_and_model(provider: str | None = None, model: str | None = None) -> tuple[str, str]:
    chosen_provider = (provider or LLM_PROVIDER or "groq").strip().lower()
    if chosen_provider == "groq":
        return "groq", model or GROQ_MODEL
    if chosen_provider == "gemini":
        return "gemini", model or GEMINI_MODEL
    raise ValueError(f"Unsupported LLM provider '{chosen_provider}'. Expected 'groq' or 'gemini'.")


def generate_triage(
    query: str,
    chunks: list[RetrievedChunk] | None = None,
    use_rag: bool = True,
    provider: str | None = None,
    model: str | None = None,
    cache_path: Path = LLM_CACHE_PATH,
    use_cache: bool = True,
    repo_slug: str = "pallets/flask",
) -> dict[str, Any]:
    """Generate a structured bug triage report with disk caching and token/latency metadata."""
    prov, mod = resolve_provider_and_model(provider, model)
    chunk_list = chunks or []
    chunk_ids = [c.chunk_id for c in chunk_list] if use_rag else []
    key = _cache_key(prov, mod, use_rag, query, chunk_ids, repo_slug=repo_slug)

    cache = _load_cache(cache_path) if use_cache else {}
    if use_cache and key in cache:
        cached = dict(cache[key])
        cached["cached"] = True
        return cached

    user_prompt = build_user_prompt(query, chunk_list, use_rag=use_rag, repo_slug=repo_slug)
    t0 = time.perf_counter()
    if prov == "groq":
        raw_text, token_info = _call_groq(user_prompt, mod)
    else:
        raw_text, token_info = _call_gemini(user_prompt, mod)
    latency_ms = round((time.perf_counter() - t0) * 1000.0, 1)

    parsed = _extract_json_object(raw_text)
    if isinstance(parsed.get("citations"), list):
        parsed["citations"] = [c for c in parsed["citations"] if isinstance(c, dict)]
    try:
        report = TriageReport.model_validate(parsed)
    except ValidationError as exc:
        raise ValueError(f"LLM returned invalid triage JSON schema: {exc}\nRaw: {raw_text[:500]}") from exc

    result = {
        "provider": prov,
        "model": mod,
        "use_rag": use_rag,
        "latency_ms": latency_ms,
        "tokens": token_info,
        "cached": False,
        "retrieved_chunks": [
            {
                "chunk_id": c.chunk_id,
                "file_path": c.file_path,
                "symbol_name": c.symbol_name,
                "start_line": c.start_line,
                "end_line": c.end_line,
                "score": round(c.score, 4),
            }
            for c in chunk_list
        ] if use_rag else [],
        "report": report.model_dump(),
    }

    if use_cache:
        cache[key] = result
        _save_cache(cache_path, cache)
    return result


def main() -> None:
    parser = argparse.ArgumentParser(description="Run single-issue RAG bug triage.")
    parser.add_argument("--issue-number", type=int, help="Issue number from data/eval_issues.json")
    parser.add_argument("--query", type=str, help="Custom bug description text")
    parser.add_argument("--mode", default="ast_dense", help="Retrieval mode (default: ast_dense)")
    parser.add_argument("--top-k", type=int, default=5, help="Number of AST code chunks to retrieve")
    parser.add_argument("--no-rag", action="store_true", help="Disable retrieval (zero-shot baseline)")
    parser.add_argument("--provider", default=None, help="groq or gemini")
    parser.add_argument("--model", default=None, help="Optional model override")
    args = parser.parse_args()

    if args.issue_number is not None:
        issues = json.loads(EVAL_DATASET_PATH.read_text(encoding="utf-8"))
        match = next((i for i in issues if i["issue_number"] == args.issue_number), None)
        if match is None:
            print(f"[ERROR] Issue #{args.issue_number} not found in {EVAL_DATASET_PATH}", file=sys.stderr)
            sys.exit(1)
        query = f"{match['issue_title']}\n\n{match['issue_body']}"
        print(f"Triaging Issue #{match['issue_number']}: {match['issue_title']}")
        print(f"Actual fix PR #{match['pr_number']} files: {match['ground_truth_files']}\n")
    elif args.query:
        query = args.query
    else:
        parser.error("Provide either --issue-number or --query")
        return

    chunks: list[RetrievedChunk] = []
    if not args.no_rag:
        retriever = CodeRetriever()
        chunks = retriever.retrieve(query=query, mode=args.mode, top_k=args.top_k)

    result = generate_triage(
        query=query,
        chunks=chunks,
        use_rag=not args.no_rag,
        provider=args.provider,
        model=args.model,
    )
    print(json.dumps(result, indent=2))


if __name__ == "__main__":
    main()
