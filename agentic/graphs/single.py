"""One agent with tools, as a LangGraph state graph.

    start -> agent <-> tools          the model chooses the tools and may chain them
             agent -> push_back       it tried to answer without searching
             agent -> answer          step limit reached, or an empty reply
             ... -> finalize          citations checked, conversation memory updated
"""

import operator
import re
import time
from dataclasses import dataclass, field
from typing import Annotated, TypedDict

from langchain_core.messages import AIMessage, HumanMessage, SystemMessage, ToolMessage
from langchain_core.runnables import RunnableConfig
from langchain_core.tools import tool
from langgraph.graph import END, START, StateGraph

from .. import prompts
from ..config import Settings
from ..llm import LLMClient, parse_json, text_of
from ..tools.base import number_sources

HISTORY_MESSAGES = 6
OUT_OF_SCOPE_MARK = "OUT_OF_SCOPE"

NOT_FOUND = {
    "en": "I couldn't find reliable information about this in my sources, so I won't guess.",
    "fr": "Je n'ai pas trouvé d'information fiable à ce sujet dans mes sources, je préfère ne pas deviner.",
    "ar": "لم أجد معلومات موثوقة حول هذا في مصادري، لذلك لن أخمّن.",
}
OUT_OF_SCOPE = {
    "en": "I can only help with health questions and finding a doctor.",
    "fr": "Je peux seulement répondre aux questions de santé et aider à trouver un médecin.",
    "ar": "يمكنني المساعدة فقط في الأسئلة الصحية وإيجاد طبيب.",
}
DISCLAIMER = {
    "en": "⚠️ Educational information only, not a diagnosis. Ask a health professional.",
    "fr": "⚠️ Information éducative, pas un diagnostic. Consultez un professionnel de santé.",
    "ar": "⚠️ معلومات تثقيفية فقط وليست تشخيصاً. استشر مختصاً في الصحة.",
}


@tool
def search_documents(query: str) -> str:
    """Search the medical Q&A corpus (MedQuAD, NIH): definitions, symptoms, causes, treatments, prevention."""
    return ""


@tool
def query_database(query: str) -> str:
    """Ask the doctor directory in plain language: specialties for a condition, doctors by city, fee,
    language or availability, counts and averages."""
    return ""


@tool
def search_web(query: str) -> str:
    """Search the web for recent news, guidelines or anything missing from the corpus."""
    return ""


# tool name -> (schema shown to the model, source name). Only tools that exist are offered.
TOOLS = {
    "search_documents": (search_documents, "documents"),
    "query_database": (query_database, "sql"),
    "search_web": (search_web, "web"),
}


@dataclass
class RunContext:
    """What one question needs: handed to every node through the config."""

    settings: Settings
    llm: LLMClient
    tools: dict
    started: float = field(default_factory=time.perf_counter)

    def event(self, node: str, action: str, **detail) -> dict:
        return {"node": node, "action": action, "at_s": round(time.perf_counter() - self.started, 3), **detail}


class AgentState(TypedDict, total=False):
    question: str
    history: Annotated[list, operator.add]      # conversation memory, kept by the checkpointer
    messages: list                              # everything below is reset for each question
    sources: list
    searches: int
    steps: int
    pushed_back: bool
    status: str
    draft: str
    answer: str
    trace: list


def detect_language(text: str) -> str:
    if re.search(r"[\u0600-\u06FF]", text):
        return "ar"
    french = r"\b(le|la|les|des|une?|est|quels?|quelles?|comment|pourquoi|je|mon|ma|pour|avec|chez)\b|[éèêàçù]"
    return "fr" if re.search(french, text, flags=re.IGNORECASE) else "en"


def evidence_block(numbered: list) -> str:
    """`numbered` is a list of (citation number, source)."""
    body = "\n\n".join(f"[{n}] ({s['type']}) {s['title']}\n{s['content']}" for n, s in numbered)
    return f"<evidence>\n{body or '(nothing found)'}\n</evidence>"


def _context(config: RunnableConfig) -> RunContext:
    return config["configurable"]["ctx"]


def _recover_tool_call(reply: AIMessage) -> AIMessage:
    """Small local models sometimes write a tool call as JSON text: turn it into a real call."""
    if reply.tool_calls:
        return reply
    data = parse_json(text_of(reply)) or {}
    arguments = data.get("parameters") or data.get("arguments")
    if data.get("name") in TOOLS and isinstance(arguments, dict):
        return AIMessage(content="", tool_calls=[{"name": data["name"], "args": arguments, "id": "from_text"}])
    return reply


def start(state: AgentState, config: RunnableConfig):
    messages = [SystemMessage(prompts.AGENT)]
    for past in (state.get("history") or [])[-HISTORY_MESSAGES:]:
        kind = HumanMessage if past["role"] == "user" else AIMessage
        messages.append(kind(past["content"]))
    messages.append(HumanMessage(state["question"]))
    return {"messages": messages, "sources": [], "searches": 0, "steps": 0, "pushed_back": False,
            "status": "ok", "draft": "", "answer": "", "trace": []}


def agent(state: AgentState, config: RunnableConfig):
    ctx = _context(config)
    offered = [schema for schema, source in TOOLS.values() if source in ctx.tools]
    reply = _recover_tool_call(ctx.llm.invoke(state["messages"], "agent", tools=offered))
    steps = state["steps"] + 1
    chosen = [call["name"] for call in reply.tool_calls]
    update = {"messages": state["messages"] + [reply], "steps": steps,
              "trace": state["trace"] + [ctx.event("agent", "decide", step=steps, tools=chosen or ["answer"])]}
    if not chosen:
        text = text_of(reply)
        if OUT_OF_SCOPE_MARK in text and not state["searches"]:
            update["status"] = "out_of_scope"
        elif state["sources"]:
            update["draft"] = text
    return update


def tools(state: AgentState, config: RunnableConfig):
    ctx = _context(config)
    messages, sources, events = list(state["messages"]), list(state["sources"]), list(state["trace"])
    searches = state["searches"]
    for call in state["messages"][-1].tool_calls:
        source = TOOLS.get(call["name"], (None, None))[1]
        if source not in ctx.tools:
            messages.append(ToolMessage(f"There is no tool called {call['name']}.", tool_call_id=call["id"]))
            events.append(ctx.event("tools", "unknown_tool", tool=call["name"]))
            continue
        query = str(call.get("args", {}).get("query") or state["question"])
        searches += 1
        try:
            found = ctx.tools[source](query, ctx.llm)
        except Exception as error:      # no network, no index, bad query: the agent is told and reacts
            messages.append(ToolMessage(f"The search failed: {error}", tool_call_id=call["id"]))
            events.append(ctx.event("tools", "error", tool=call["name"], query=query, error=str(error)))
            continue
        sources = number_sources(sources + found)
        keys = {item["key"] for item in found}
        numbered = [(n, item) for n, item in enumerate(sources, 1) if item["key"] in keys]
        messages.append(ToolMessage(evidence_block(numbered), tool_call_id=call["id"]))
        events.append(ctx.event("tools", "search", tool=call["name"], query=query, results=len(found)))
    return {"messages": messages, "sources": sources, "searches": searches, "trace": events}


def push_back(state: AgentState, config: RunnableConfig):
    ctx = _context(config)
    reminder = HumanMessage("You have no evidence yet. Call a tool before answering.")
    return {"messages": state["messages"] + [reminder], "pushed_back": True,
            "trace": state["trace"] + [ctx.event("agent", "answer_without_search_rejected")]}


def answer(state: AgentState, config: RunnableConfig):
    """Last resort writer: no tools, only the evidence collected so far."""
    ctx = _context(config)
    if not state["sources"]:
        return {"status": "no_result", "trace": state["trace"] + [ctx.event("answer", "no_evidence")]}
    request = f"Question: {state['question']}\n\n{evidence_block(list(enumerate(state['sources'], 1)))}"
    draft = ctx.llm.chat(prompts.ANSWER, request, "answer")
    return {"draft": draft, "trace": state["trace"] + [ctx.event("answer", "written")]}


def finalize(state: AgentState, config: RunnableConfig):
    ctx = _context(config)
    status, language = state["status"], detect_language(state["question"])
    if status == "out_of_scope":
        reply = OUT_OF_SCOPE[language]
    elif status == "no_result" or not state["draft"]:
        status, reply = "no_result", NOT_FOUND[language]
        # A broken source (missing index, no network) must not look like "nothing exists".
        errors = [step["error"] for step in state["trace"] if step["action"] == "error"]
        if errors:
            reply += f"\n\n⚠️ {errors[-1][:300]}"
    else:
        # Drop citation numbers that do not point to a source.
        total = len(state["sources"])
        reply = re.sub(r"\s?\[(\d+)\]", lambda m: m.group(0) if 1 <= int(m.group(1)) <= total else "",
                       state["draft"])
    remembered = [{"role": "user", "content": state["question"]},
                  {"role": "assistant", "content": reply[:600]}]
    if status == "ok":
        reply += "\n\n" + DISCLAIMER[language]
    return {"answer": reply, "status": status, "history": remembered,
            "trace": state["trace"] + [ctx.event("finalize", "done", status=status)]}


def _after_agent(state: AgentState, config: RunnableConfig):
    ctx = _context(config)
    room = state["steps"] < ctx.settings.max_agent_steps and ctx.llm.calls_left() > 1
    if state["messages"][-1].tool_calls:
        return "tools" if room else "answer"
    if state["status"] == "out_of_scope" or state["draft"]:
        return "finalize"
    if not state["searches"] and not state["pushed_back"] and room:
        return "push_back"
    return "answer"


def _after_tools(state: AgentState, config: RunnableConfig):
    return "agent" if _context(config).llm.calls_left() > 1 else "answer"


def build_agent_graph(checkpointer=None):
    graph = StateGraph(AgentState)
    for name, node in [("start", start), ("agent", agent), ("tools", tools), ("push_back", push_back),
                       ("answer", answer), ("finalize", finalize)]:
        graph.add_node(name, node)
    graph.add_edge(START, "start")
    graph.add_edge("start", "agent")
    graph.add_conditional_edges("agent", _after_agent, ["tools", "push_back", "answer", "finalize"])
    graph.add_conditional_edges("tools", _after_tools, ["agent", "answer"])
    graph.add_edge("push_back", "agent")
    graph.add_edge("answer", "finalize")
    graph.add_edge("finalize", END)
    return graph.compile(checkpointer=checkpointer)
