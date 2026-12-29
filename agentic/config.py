"""Central settings. Every value can be overridden in a .env file (see .env.example)."""

import os
from dataclasses import dataclass, fields, replace
from pathlib import Path

from dotenv import load_dotenv

ROOT = Path(__file__).resolve().parent.parent
DEFAULT_MODELS = {"ollama": "llama3.1:8b", "groq": "openai/gpt-oss-20b"}


@dataclass(frozen=True)
class Settings:
    # Model
    llm_provider: str = "ollama"            # "ollama" or "groq"
    llm_model: str = ""                     # empty = provider default
    temperature: float = 0.1
    max_tokens: int = 1024
    num_ctx: int = 8192                     # Ollama context window
    ollama_url: str = "http://localhost:11434"

    # Search
    top_k: int = 5
    web_results: int = 5

    # Limits
    max_agent_steps: int = 4                # tool-calling turns per question
    max_llm_calls: int = 12                 # hard budget per question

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
                values[item.name] = type(item.default)(raw)
        return replace(cls(**values), **overrides)
