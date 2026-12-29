"""The public entry point, used by the terminal chat, the tests and later the interface."""

import time

from langgraph.checkpoint.memory import InMemorySaver

from .config import Settings
from .graphs import build_agent_graph
from .graphs.single import RunContext
from .llm import BudgetExceeded, LLMClient, Meter, build_chat_model
from .tools.registry import default_tools


class MediGuideAssistant:
    def __init__(self, settings: Settings = None, llm=None, tools: dict = None):
        self.settings = settings or Settings.from_env()
        self.model = llm or build_chat_model(self.settings)
        self.tools = tools if tools is not None else default_tools(self.settings)
        self.graph = build_agent_graph(checkpointer=InMemorySaver())

    def ask(self, question: str, thread_id: str = "default") -> dict:
        """Answer one question. Questions with the same thread_id share the conversation memory."""
        started = time.perf_counter()
        meter = Meter()
        ctx = RunContext(self.settings, LLMClient(self.model, meter, self.settings.max_llm_calls), self.tools)
        config = {"configurable": {"thread_id": thread_id, "ctx": ctx}, "recursion_limit": 40}
        try:
            state = self.graph.invoke({"question": question}, config)
            answer, status = state["answer"], state["status"]
        except BudgetExceeded as error:
            state = self.graph.get_state(config).values
            status, answer = "error", f"I stopped before finishing: {error}."
        except Exception as error:      # model server down, wrong API key...
            state = self.graph.get_state(config).values
            status = "error"
            answer = (f"I couldn't complete the request: {type(error).__name__}: {error}\n"
                      "Check that the model is reachable (for Ollama: `ollama serve`).")
        return {
            "question": question,
            "answer": answer,
            "status": status,
            "sources": state.get("sources", []),
            "trace": state.get("trace", []),
            "metrics": {**meter.as_dict(), "latency_s": round(time.perf_counter() - started, 3)},
        }
