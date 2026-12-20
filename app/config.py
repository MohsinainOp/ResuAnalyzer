"""Central settings, read from environment variables (see .env.example)."""
import os
from dataclasses import dataclass
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent


def _load_dotenv() -> None:
    env = ROOT / ".env"
    if not env.exists():
        return
    for line in env.read_text().splitlines():
        line = line.strip()
        if line and not line.startswith("#") and "=" in line:
            k, v = line.split("=", 1)
            os.environ.setdefault(k.strip(), v.strip())


_load_dotenv()


@dataclass(frozen=True)
class Settings:
    llm_api_key: str = os.getenv("LLM_API_KEY", "")
    llm_base_url: str = os.getenv("LLM_BASE_URL", "https://openrouter.ai/api/v1")
    llm_model: str = os.getenv("LLM_MODEL", "openai/gpt-4o-mini")
    qdrant_url: str = os.getenv("QDRANT_URL", "")
    owner_name: str = os.getenv("OWNER_NAME", "Syed Mohsinain Ali")
    owner_email: str = os.getenv("OWNER_EMAIL", "colleagebrain@gmail.com")
    min_relevance: float = float(os.getenv("MIN_RELEVANCE", "0.08"))
    rate_limit_per_min: int = int(os.getenv("RATE_LIMIT_PER_MIN", "20"))
    knowledge_file: Path = ROOT / "data" / "cv_knowledge.md"
    outbox_file: Path = Path(os.getenv("OUTBOX_FILE", str(ROOT / "outbox" / "messages.jsonl")))


def get_settings() -> Settings:
    return Settings()
