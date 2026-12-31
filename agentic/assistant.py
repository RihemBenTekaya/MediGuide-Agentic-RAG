"""The public entry point, used by the terminal chat, the web interface, the scripts and the tests."""

import time
from concurrent.futures import ThreadPoolExecutor

from langgraph.checkpoint.memory import InMemorySaver

from .config import Settings
from .graphs import GRAPHS
from .graphs.single import RunContext
from .llm import BudgetExceeded, LLMClient, Meter, build_chat_model
from .tools.registry import default_tools


class MediGuideAssistant:
    def __init__(self, settings: Settings = None, llm=None, tools: dict = None):
        self.settings = settings or Settings.from_env()
        self.model = llm or build_chat_model(self.settings)
        self.tools = tools if tools is not None else default_tools(
            self.settings, medicines=self.settings.architecture == "multi")
        self.graph = GRAPHS[self.settings.architecture](checkpointer=InMemorySaver())

    def warm_up(self) -> list:
        """Load the model and the document index now rather than during the first question.

        Returns the problems found as text; the assistant still works with what is available."""
        jobs = [lambda: self.model.invoke("Reply with: OK")]
        if "documents" in self.tools:
            jobs.append(lambda: self.tools["documents"]("anemia", None))
        with ThreadPoolExecutor() as pool:
            errors = [future.exception() for future in [pool.submit(job) for job in jobs]]
        return [f"{type(error).__name__}: {error}" for error in errors if error]

    def ask(self, question: str, thread_id: str = "default", on_step=None) -> dict:
        """Answer one question. Questions with the same thread_id share the conversation memory.

        on_step(event) is called for each new line of the trace, while the agent works."""
        started = time.perf_counter()
        meter = Meter()
        ctx = RunContext(self.settings, LLMClient(self.model, meter, self.settings.max_llm_calls), self.tools)
        config = {"configurable": {"thread_id": thread_id, "ctx": ctx}, "recursion_limit": 40}
        try:
            seen = 0
            for update in self.graph.stream({"question": question}, config, stream_mode="updates"):
                for change in update.values():      # what one node just returned
                    trace = (change or {}).get("trace", [])
                    for event in trace[seen:] if on_step else []:
                        on_step(event)
                    seen = max(seen, len(trace))
            state = self.graph.get_state(config).values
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
