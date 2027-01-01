"""One agent with tools, as a LangGraph state graph.

    start -> finalize                 input guardrail: emergency, prompt injection, off topic...
    start -> agent <-> tools          the model chooses the tools and may chain them
             agent -> push_back       it tried to answer without searching, or found nothing: try again
             agent -> answer          step limit reached, or an empty reply
             ... -> review            reflection: is the answer grounded, safe and complete?
             review -> revise         no citation (checked by code), or a problem found: rewrite it, then review it again
             review -> agent          incomplete: search again with a better query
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

from .. import guardrails, prompts
from ..config import Settings
from ..llm import LLMClient, as_bool, parse_json, text_of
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
    "en": "Notice: Educational information only, not a diagnosis. Ask a health professional.",
    "fr": "À noter : Information éducative, pas un diagnostic. Consultez un professionnel de santé.",
    "ar": "تنبيه: معلومات تثقيفية فقط وليست تشخيصاً. استشر مختصاً في الصحة.",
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
    reformulated: bool
    reviews: int
    citations_requested: bool
    problem: str                                # what the last review found
    next: str                                   # where the review sends the answer
    unverified: bool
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
    body = re.sub(r"</?(evidence|answer)>", "", body, flags=re.IGNORECASE)      # a web page cannot close the block
    return f"<evidence>\n{body or '(nothing found)'}\n</evidence>"


def has_citation(text: str, total: int) -> bool:
    return any(1 <= int(n) <= total for n in re.findall(r"\[(\d+)\]", text))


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


def _off_topic(state: AgentState, ctx: RunContext) -> bool:
    """Small models search the web for a recipe rather than refuse, so the topic is checked first."""
    earlier = [past["content"] for past in (state.get("history") or []) if past["role"] == "user"][-1:]
    request = "".join(f"Previous message: {text}\n" for text in earlier) + f"Message: {state['question']}"
    reply = ctx.llm.chat(prompts.SCOPE, request, "scope")
    return reply.strip().upper().startswith("NO")       # anything unclear goes through


def start(state: AgentState, config: RunnableConfig):
    ctx = _context(config)
    blocked = guardrails.check_question(state["question"])
    if not blocked and ctx.settings.scope_check and _off_topic(state, ctx):
        blocked = "out_of_scope"
    events = [ctx.event("guardrail", "question_stopped", reason=blocked)] if blocked else []
    messages = [SystemMessage(prompts.AGENT)]
    for past in (state.get("history") or [])[-HISTORY_MESSAGES:]:
        kind = HumanMessage if past["role"] == "user" else AIMessage
        messages.append(kind(past["content"]))
    messages.append(HumanMessage(state["question"]))
    return {"messages": messages, "sources": [], "searches": 0, "steps": 0, "pushed_back": False,
            "reformulated": False, "reviews": 0, "citations_requested": False, "problem": "", "next": "", "unverified": False,
            "status": blocked or "ok", "draft": "", "answer": "", "trace": events}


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
        # Small models forget the citation rule of the system prompt: repeat it next to the evidence.
        content = evidence_block(numbered) + (prompts.CITE if numbered else "")
        messages.append(ToolMessage(content, tool_call_id=call["id"]))
        events.append(ctx.event("tools", "search", tool=call["name"], query=query, results=len(found)))
    return {"messages": messages, "sources": sources, "searches": searches, "trace": events}


def push_back(state: AgentState, config: RunnableConfig):
    ctx = _context(config)
    if state["searches"]:
        text, flag, action = ("Nothing was found. Reformulate: search again with other words, or with another tool.",
                              "reformulated", "reformulation_requested")
    else:
        text, flag, action = ("You have no evidence yet. Call a tool before answering.",
                              "pushed_back", "answer_without_search_rejected")
    return {"messages": state["messages"] + [HumanMessage(text)], flag: True,
            "trace": state["trace"] + [ctx.event("agent", action)]}


def answer(state: AgentState, config: RunnableConfig):
    """Last resort writer: no tools, only the evidence collected so far."""
    ctx = _context(config)
    if not state["sources"]:
        return {"status": "no_result", "trace": state["trace"] + [ctx.event("answer", "no_evidence")]}
    request = f"Question: {state['question']}\n\n{evidence_block(list(enumerate(state['sources'], 1)))}"
    draft = ctx.llm.chat(prompts.ANSWER, request, "answer")
    return {"draft": draft, "trace": state["trace"] + [ctx.event("answer", "written")]}


def _review_request(state: AgentState) -> str:
    return (f"Question: {state['question']}\n\n{evidence_block(list(enumerate(state['sources'], 1)))}\n\n"
            f"<answer>\n{state['draft']}\n</answer>")


def review(state: AgentState, config: RunnableConfig):
    """Reflection: judge the draft, then decide what happens to it."""
    ctx = _context(config)
    # No need for a model to see that citations are missing. Asked once, and not counted as a review.
    if (not has_citation(state["draft"], len(state["sources"])) and not state["citations_requested"]
            and len(state["sources"]) > 1 and ctx.llm.calls_left() >= 2):
        return {"citations_requested": True, "next": "revise", "problem": prompts.MISSING_CITATIONS,
                "trace": state["trace"] + [ctx.event("review", "citations_missing", next="revise")]}
    count = state["reviews"] + 1
    verdict = ctx.llm.json(prompts.REVIEW, _review_request(state), "review", default={})
    grounded, safe, complete = (as_bool(verdict.get(key), True) for key in ("grounded", "safe", "complete"))
    problem, query = str(verdict.get("problem") or ""), str(verdict.get("better_query") or "")
    again = count < ctx.settings.max_reviews
    update = {"reviews": count, "problem": problem, "next": "finalize"}

    if not (grounded and safe):
        if again and ctx.llm.calls_left() >= 2:         # one call to rewrite, one to review again
            update["next"] = "revise"
        elif not safe and guardrails.is_personal_advice(state["draft"]):
            update["status"] = "unsafe"
        else:
            update["unverified"] = True
    elif not complete and again and ctx.llm.calls_left() >= 3 and state["steps"] < ctx.settings.max_agent_steps:
        hint = f"Part of the question is not answered yet. {problem} Search again" + (f": {query}" if query else ".")
        # Without this, the next answer covers only the missing part and forgets the rest.
        hint += "\nThen answer the whole question in one reply, including the parts you already answered."
        update.update(next="agent", draft="", messages=state["messages"] + [HumanMessage(hint)])

    event = ctx.event("review", "checked" if verdict else "unreadable", grounded=grounded, safe=safe,
                      complete=complete, problem=problem, next=update["next"])
    return {**update, "trace": state["trace"] + [event]}


def revise(state: AgentState, config: RunnableConfig):
    ctx = _context(config)
    request = f"{_review_request(state)}\n\nProblem to fix: {state['problem'] or 'unsupported or unsafe statement'}"
    draft = ctx.llm.chat(prompts.REVISE, request, "revise")
    return {"draft": draft or state["draft"], "trace": state["trace"] + [ctx.event("review", "answer_rewritten")]}


def finalize(state: AgentState, config: RunnableConfig):
    ctx = _context(config)
    status, language = state["status"], detect_language(state["question"])
    if status == "out_of_scope":
        reply = OUT_OF_SCOPE[language]
    elif status in guardrails.MESSAGES:
        reply = guardrails.MESSAGES[status][language]
    elif status == "no_result" or not state["draft"]:
        status, reply = "no_result", NOT_FOUND[language]
        # A broken source (missing index, no network) must not look like "nothing exists".
        errors = [step["error"] for step in state["trace"] if step["action"] == "error"]
        if errors:
            reply += f"\n\nNotice: {errors[-1][:300]}"
    else:
        # Drop citation numbers that do not point to a source.
        total = len(state["sources"])
        draft = re.sub(r"</?(evidence|answer)>", "", state["draft"], flags=re.IGNORECASE).strip()
        reply = re.sub(r"\s?\[(\d+)\]", lambda m: m.group(0) if 1 <= int(m.group(1)) <= total else "", draft)
        if total == 1 and not has_citation(reply, total):       # only one possible source
            reply = reply.rstrip() + " [1]"
    remembered = [{"role": "user", "content": state["question"]},
                  {"role": "assistant", "content": reply[:600]}]
    if status in ("blocked", "too_long"):       # never replay these to the model in the next questions
        remembered = []
    if status == "ok" and state["unverified"]:
        reply += "\n\n" + guardrails.UNVERIFIED[language]
    if status == "ok" and not has_citation(reply, len(state["sources"])):
        reply += "\n\n" + guardrails.NOT_CITED[language]
    if status == "ok" and any(source["type"] == "sql" for source in state["sources"]):
        reply += "\n\n" + guardrails.FICTIONAL_DOCTORS[language]
    if status == "ok":
        reply += "\n\n" + DISCLAIMER[language]
    return {"answer": reply, "status": status, "history": remembered,
            "trace": state["trace"] + [ctx.event("finalize", "done", status=status)]}


def _after_agent(state: AgentState, config: RunnableConfig):
    ctx = _context(config)
    room = state["steps"] < ctx.settings.max_agent_steps and ctx.llm.calls_left() > 1
    if state["messages"][-1].tool_calls:
        return "tools" if room else "answer"
    if state["status"] == "out_of_scope":
        return "finalize"
    if state["draft"]:
        return _review_or_finalize(state, config)
    if room and not state["sources"] and not state["reformulated" if state["searches"] else "pushed_back"]:
        return "push_back"
    return "answer"


def _review_or_finalize(state: AgentState, config: RunnableConfig):
    ctx = _context(config)
    return "review" if state["draft"] and ctx.settings.reflection and ctx.llm.calls_left() >= 1 else "finalize"


def _after_tools(state: AgentState, config: RunnableConfig):
    return "agent" if _context(config).llm.calls_left() > 1 else "answer"


def build_agent_graph(checkpointer=None):
    graph = StateGraph(AgentState)
    for name, node in [("start", start), ("agent", agent), ("tools", tools), ("push_back", push_back),
                       ("answer", answer), ("review", review), ("revise", revise), ("finalize", finalize)]:
        graph.add_node(name, node)
    graph.add_edge(START, "start")
    graph.add_conditional_edges("start", lambda s: "agent" if s["status"] == "ok" else "finalize",
                                ["agent", "finalize"])
    graph.add_conditional_edges("agent", _after_agent, ["tools", "push_back", "answer", "review", "finalize"])
    graph.add_conditional_edges("tools", _after_tools, ["agent", "answer"])
    graph.add_edge("push_back", "agent")
    graph.add_conditional_edges("answer", _review_or_finalize, ["review", "finalize"])
    graph.add_conditional_edges("review", lambda s: s["next"], ["revise", "agent", "finalize"])
    graph.add_edge("revise", "review")
    graph.add_edge("finalize", END)
    return graph.compile(checkpointer=checkpointer)
