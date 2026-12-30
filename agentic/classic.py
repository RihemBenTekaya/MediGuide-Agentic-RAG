"""The RAG of the first mini-project, behind the same interface as the agent: the "before" of the comparison.

One search in the documents, one model call, no tool choice, no memory, no review.
Prompts and emergency keywords come from src/generator.py. The model, its settings and the passages are
the agent's, so that the only difference measured is the agentic part.
"""

import sys
import time

from .config import Settings
from .llm import LLMClient, Meter, build_chat_model
from .tools.documents import SRC_DIR
from .tools.registry import default_tools


class ClassicRAG:
    def __init__(self, settings: Settings = None, llm=None, search=None):
        self.settings = settings or Settings.from_env()
        self.model = llm or build_chat_model(self.settings)
        self.search = search or default_tools(self.settings)["documents"]
        if SRC_DIR not in sys.path:
            sys.path.append(SRC_DIR)
        from generator import MedicalAnswerGenerator

        # Only its prompts are needed: skip __init__, which contacts Ollama.
        self.prompts = MedicalAnswerGenerator.__new__(MedicalAnswerGenerator)

    def ask(self, question: str, thread_id: str = "default", on_step=None) -> dict:
        started, meter, trace, sources = time.perf_counter(), Meter(), [], []

        def step(node, action, **detail):
            trace.append({"node": node, "action": action, "at_s": round(time.perf_counter() - started, 3), **detail})
            if on_step:
                on_step(trace[-1])

        try:
            if self.prompts.detect_emergency(question):
                status, answer = "emergency", self.prompts.generate_emergency_response(question)
                step("guardrail", "question_stopped", reason=status)
            else:
                sources = self.search(question, None)
                step("tools", "search", tool="search_documents", query=question, results=len(sources))
                context = "\n\n".join(f"[Document {n}]\n{s['content']}" for n, s in enumerate(sources, 1))
                infos = [{"source": s["title"], "score": s.get("score", 0)} for s in sources]
                llm = LLMClient(self.model, meter, 1)
                answer = llm.chat(self.prompts._create_system_prompt(),
                                  self.prompts._create_user_prompt(question, context, infos), "answer")
                status = "ok"
                step("answer", "written")
        except Exception as error:
            status, answer = "error", f"I couldn't complete the request: {type(error).__name__}: {error}"
        return {"question": question, "answer": answer, "status": status, "sources": sources, "trace": trace,
                "metrics": {**meter.as_dict(), "latency_s": round(time.perf_counter() - started, 3)}}
