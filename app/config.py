"""Runtime settings, read from environment variables (and an optional .env / secrets.env)."""
from __future__ import annotations

import os
from dataclasses import dataclass
from pathlib import Path

from dotenv import load_dotenv

ROOT = Path(__file__).resolve().parent.parent
for candidate in (ROOT / ".env", ROOT.parent / "secrets.env"):
    if candidate.exists():
        load_dotenv(candidate, override=False)


def _env(name: str, default: str) -> str:
    v = os.environ.get(name, "").strip()
    return v or default


@dataclass(frozen=True)
class Settings:
    # LLM: any OpenAI-compatible endpoint (Groq by default)
    llm_api_key: str = _env("GROQ_API_KEY", _env("LLM_API_KEY", ""))
    llm_base_url: str = _env("LLM_BASE_URL", "https://api.groq.com/openai/v1")
    llm_model: str = _env("LLM_MODEL", "openai/gpt-oss-120b")
    llm_fast_model: str = _env("LLM_FAST_MODEL", "openai/gpt-oss-20b")

    # storage & index
    db_path: Path = Path(_env("DB_PATH", str(ROOT / "data" / "roleradar.db")))
    companies_file: Path = Path(_env("COMPANIES_FILE", str(ROOT / "data" / "companies.json")))
    embed_model: str = _env("EMBED_MODEL", "BAAI/bge-small-en-v1.5")
    refresh_minutes: int = int(_env("REFRESH_MINUTES", "180"))
    fetch_concurrency: int = int(_env("FETCH_CONCURRENCY", "12"))
    refresh_on_start: bool = _env("REFRESH_ON_START", "1") == "1"
    # 0 = serve only (index refreshed elsewhere, e.g. the GitHub Actions job, and pulled in as
    # a snapshot). Needed on 512 MB hosts: serving peaks at ~280 MB, indexing pushes past 512.
    indexer_in_app: bool = _env("INDEXER_IN_APP", "1") == "1"

    # agent
    max_agent_steps: int = int(_env("MAX_AGENT_STEPS", "6"))


settings = Settings()
