"""Central settings. Every value can be overridden in a .env file (REFLECTION=false, TOP_K=3...)."""

import os
from dataclasses import dataclass, fields, replace
from pathlib import Path

from dotenv import load_dotenv

ROOT = Path(__file__).resolve().parent.parent
DEFAULT_MODELS = {"ollama": "llama3.1:8b", "groq": "openai/gpt-oss-20b"}


@dataclass(frozen=True)
class Settings:
    # Architecture
    architecture: str = "single"           # "single" (one agent with tools) or "multi" (orchestrator + specialists)

    # Model
    llm_provider: str = "ollama"            # "ollama" or "groq"
    llm_model: str = ""                     # empty = provider default
    temperature: float = 0.1
    max_tokens: int = 1024
    num_ctx: int = 8192                     # Ollama context window
    ollama_url: str = "http://localhost:11434"
    keep_alive: str = "30m"                 # Ollama keeps the model loaded between questions

    # Search
    top_k: int = 5
    web_results: int = 5

    # Limits
    max_agent_steps: int = 4                # tool-calling turns per question
    max_llm_calls: int = 12                 # hard budget per question

    # Guardrails
    scope_check: bool = True                # one very short model call: is it about health or a doctor?

    # Reflection
    reflection: bool = True                 # a second look at every answer before it is shown
    max_reviews: int = 2                    # reviews per question (so at most one correction)

    # Paths
    chunks_path: str = str(ROOT / "data" / "processed" / "chunks.json")
    chroma_dir: str = str(ROOT / "chroma_db")
    db_path: str = str(ROOT / "db" / "clinic.db")

    @property
    def model(self) -> str:
        return self.llm_model or DEFAULT_MODELS[self.llm_provider]

    @classmethod
    def from_env(cls, **overrides) -> "Settings":
        load_dotenv(ROOT / ".env")
        values = {}
        for item in fields(cls):
            raw = os.getenv(item.name.upper())
            if raw:
                kind = type(item.default)       # bool("false") is True, so booleans are read by hand
                values[item.name] = raw.strip().lower() in ("1", "true", "yes") if kind is bool else kind(raw)
        return replace(cls(**values), **overrides)
