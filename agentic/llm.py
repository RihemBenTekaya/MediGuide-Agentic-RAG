"""LLM factory and a metered client (calls, tokens, budget)."""

import json
import re
import threading
from typing import Any, Optional

from langchain_core.language_models.chat_models import BaseChatModel
from langchain_core.messages import AIMessage, HumanMessage, SystemMessage

from .config import Settings


class BudgetExceeded(RuntimeError):
    """Raised when a question would need more LLM calls than allowed."""


def build_chat_model(settings: Settings, model: Optional[str] = None) -> BaseChatModel:
    name = model or settings.model
    if settings.llm_provider == "ollama":
        from langchain_ollama import ChatOllama

        return ChatOllama(
            model=name,
            temperature=settings.temperature,
            num_predict=settings.max_tokens,
            num_ctx=settings.num_ctx,
            base_url=settings.ollama_url,
            keep_alive=settings.keep_alive,
        )
    if settings.llm_provider == "groq":
        from langchain_groq import ChatGroq

        return ChatGroq(
            model=name,
            temperature=settings.temperature,
            max_tokens=settings.max_tokens,
            max_retries=4,
        )
    raise ValueError(f"Unknown LLM_PROVIDER: {settings.llm_provider!r} (use 'ollama' or 'groq')")


class Meter:
    """Thread-safe counters (specialist agents may run in parallel)."""

    def __init__(self):
        self._lock = threading.Lock()
        self.calls = 0
        self.input_tokens = 0
        self.output_tokens = 0
        self.estimated = False              # True if a provider returned no usage data
        self.by_purpose: dict[str, int] = {}

    def reserve(self, purpose: str, max_calls: int) -> None:
        with self._lock:
            if self.calls >= max_calls:
                raise BudgetExceeded(f"LLM call budget reached ({max_calls}) at step '{purpose}'")
            self.calls += 1
            self.by_purpose[purpose] = self.by_purpose.get(purpose, 0) + 1

    def add_tokens(self, input_tokens: int, output_tokens: int, estimated: bool = False) -> None:
        with self._lock:
            self.input_tokens += input_tokens
            self.output_tokens += output_tokens
            self.estimated = self.estimated or estimated

    def as_dict(self) -> dict:
        return {
            "llm_calls": self.calls,
            "input_tokens": self.input_tokens,
            "output_tokens": self.output_tokens,
            "total_tokens": self.input_tokens + self.output_tokens,
            "tokens_estimated": self.estimated,
            "calls_by_step": dict(self.by_purpose),
        }


def text_of(message: AIMessage) -> str:
    content = message.content
    if isinstance(content, list):
        content = "".join(p.get("text", "") if isinstance(p, dict) else str(p) for p in content)
    # Reasoning models may wrap their scratchpad in <think> tags.
    return re.sub(r"<think>.*?</think>", "", content, flags=re.DOTALL).strip()


def parse_json(text: str) -> Optional[dict]:
    """Extract the first JSON object from a model reply (small models add prose around it)."""
    decoder = json.JSONDecoder()
    for match in re.finditer(r"\{", text):
        try:
            value, _ = decoder.raw_decode(text[match.start():])
        except json.JSONDecodeError:
            continue
        if isinstance(value, dict):
            return value
    return None


def as_bool(value: Any, default: bool) -> bool:
    if isinstance(value, bool):
        return value
    if isinstance(value, str):
        return value.strip().lower() in ("true", "yes", "oui", "1")
    return default


class LLMClient:
    def __init__(self, model: BaseChatModel, meter: Meter, max_calls: int):
        self.model = model
        self.meter = meter
        self.max_calls = max_calls

    def calls_left(self) -> int:
        return self.max_calls - self.meter.calls

    def invoke(self, messages: list, purpose: str, tools: Optional[list] = None) -> AIMessage:
        self.meter.reserve(purpose, self.max_calls)
        model = self.model.bind_tools(tools) if tools else self.model
        reply = model.invoke(messages)
        usage = getattr(reply, "usage_metadata", None)
        if usage:
            self.meter.add_tokens(usage.get("input_tokens", 0), usage.get("output_tokens", 0))
        else:
            sent = sum(len(str(m.content)) for m in messages)
            self.meter.add_tokens(sent // 4, len(str(reply.content)) // 4, estimated=True)
        return reply

    def chat(self, system: str, user: str, purpose: str) -> str:
        return text_of(self.invoke([SystemMessage(system), HumanMessage(user)], purpose))

    def json(self, system: str, user: str, purpose: str, default: dict) -> dict:
        parsed = parse_json(self.chat(system, user, purpose))
        return parsed if parsed is not None else dict(default)
