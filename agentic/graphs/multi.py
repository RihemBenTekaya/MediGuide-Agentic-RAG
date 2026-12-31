"""An orchestrator and specialist agents, as a LangGraph state graph.

    start -> finalize                       same input guardrails as the single agent
    start -> orchestrator                   the model splits the question into tasks, one per specialist
             orchestrator => specialist     the chosen specialists work in parallel, each on its own source
                             specialist     writes its query, searches, reformulates once if it finds nothing
             => collect                     their results are merged and numbered
             collect -> orchestrator        nothing found at all: delegate again, once
             collect -> write -> review     one answer from all the evidence, then the same reflection as the single agent
             review -> orchestrator         incomplete: delegate the missing part

A specialist sees only its task, not the conversation nor the other sources: its prompt stays short and focused.
"""

from typing import Annotated

from langchain_core.runnables import RunnableConfig
from langgraph.graph import END, START, StateGraph
from langgraph.types import Send

from .. import prompts
from ..llm import text_of
from ..tools.base import number_sources
from .single import (AgentState, _context, _review_or_finalize, evidence_block, finalize, review, revise, start)

# source -> (what the orchestrator is told, tool name in the trace, how the specialist writes its query)
# The SQL and medicine tools already read plain language with the model: no query to write before the first search.
SPECIALISTS = {
    "documents": ("general medical knowledge: definitions, symptoms, causes, treatments, prevention",
                  "search_documents", "a medical encyclopedia. Write a short question in English about one disease"),
    "sql": ("the directory of doctors: name, specialty, city, fee, language, days, counts and averages",
            "query_database", None),
    "web": ("recent news, current guidelines, or what the user explicitly asks to look for on the web",
            "search_web", "a web search engine. Write 4 to 8 English keywords"),
    "medicines": ("official leaflet of a medicine named in the question: uses, side effects, interactions, warnings",
                  "search_medicines", None),
}


def gather(current: list, new):
    """Specialists running in parallel add their report; None starts a new round."""
    return [] if new is None else (current or []) + new


class MultiState(AgentState, total=False):
    tasks: list                                 # (source, task) of the current round
    done: list                                  # tasks of the earlier rounds
    reports: Annotated[list, gather]


def begin(state: MultiState, config: RunnableConfig):
    return {**start(state, config), "tasks": [], "done": [], "reports": None}


def orchestrator(state: MultiState, config: RunnableConfig):
    ctx = _context(config)
    team = [source for source in SPECIALISTS if source in ctx.tools]
    system = prompts.ORCHESTRATOR.format(team="\n".join(f"- {s}: {SPECIALISTS[s][0]}" for s in team))
    earlier = "".join(f"{past['role']}: {past['content']}\n" for past in (state.get("history") or [])[-4:])
    request = (f"Conversation so far:\n{earlier}\n" if earlier else "") + f"Question: {state['question']}"
    if state["done"]:
        request += ("\n\nAlready done: " + "; ".join(f"{source}: {task}" for source, task in state["done"])
                    + f"\nStill missing: {state['problem'] or 'nothing was found'}"
                    + "\nDelegate only the missing part, with other words or to another specialist.")
    plan = ctx.llm.json(system, request, "orchestrator", default={})
    tasks = [(source, plan[source].strip()) for source in team
             if isinstance(plan.get(source), str)
             and plan[source].strip(' .').lower() not in ("", "none", "null", "n/a", "no")]
    tasks = [task for task in tasks if task not in state["done"]]
    if not tasks and not state["done"]:         # unreadable plan: the documents are the safest first source
        tasks = [(team[0], state["question"])]
    return {"tasks": tasks, "steps": state["steps"] + 1, "reports": None,
            "trace": state["trace"] + [ctx.event("orchestrator", "delegate", tasks=dict(tasks))]}


def _dispatch(state: MultiState):
    return [Send("specialist", {"source": source, "task": task}) for source, task in state["tasks"]] or "write"


def specialist(job: dict, config: RunnableConfig):
    ctx = _context(config)
    source, task = job["source"], job["task"]
    _, tool, target = SPECIALISTS[source]
    found, events, problem, query = [], [], "", task
    for attempt in (1, 2):
        if target or problem:
            system = prompts.SPECIALIST.format(target=target or "a tool that reads plain English requests")
            request = f"Task: {task}" + (f"\nThis query failed: {query}\nReason: {problem}\nWrite another one."
                                         if problem else "")
            if ctx.llm.calls_left() > 3:        # keep enough calls to write and review the answer
                query = text_of(ctx.llm.invoke(prompts.pair(system, request), source)).strip(' "\n') or task
        try:
            found = ctx.tools[source](query, ctx.llm)
        except Exception as error:              # no network, no index, bad query: reported, never hidden
            problem = str(error)
            events.append(ctx.event(source, "error", tool=tool, query=query, error=problem))
        else:
            events.append(ctx.event(source, "search", tool=tool, query=query, results=len(found)))
            problem = "" if found else "no result"
        if found or ctx.llm.calls_left() <= 3:
            break
    return {"reports": [{"source": source, "found": found, "events": events}]}


def collect(state: MultiState, config: RunnableConfig):
    order = [source for source, _ in state["tasks"]]        # parallel work ends in any order: keep numbering stable
    reports = sorted(state["reports"], key=lambda report: order.index(report["source"]))
    events = sorted((event for report in reports for event in report["events"]), key=lambda event: event["at_s"])
    return {"sources": number_sources(state["sources"] + [item for report in reports for item in report["found"]]),
            "searches": state["searches"] + len(events), "done": state["done"] + state["tasks"],
            "trace": state["trace"] + events}


def write(state: MultiState, config: RunnableConfig):
    ctx = _context(config)
    if not state["sources"]:
        return {"status": "no_result", "trace": state["trace"] + [ctx.event("writer", "no_evidence")]}
    # The tasks say what a follow-up such as "And in Tunis?" means.
    meaning = "; ".join(task for _, task in state["done"])
    request = (f"Question: {state['question']}\n(It was understood as: {meaning})\n\n"
               f"{evidence_block(list(enumerate(state['sources'], 1)))}{prompts.CITE}")
    draft = ctx.llm.chat(prompts.ANSWER, request, "writer")
    return {"draft": draft, "trace": state["trace"] + [ctx.event("writer", "written")]}


def _after_collect(state: MultiState, config: RunnableConfig):
    again = not state["sources"] and state["steps"] < 2 and _context(config).llm.calls_left() > 4
    return "orchestrator" if again else "write"


def build_multi_agent_graph(checkpointer=None):
    graph = StateGraph(MultiState)
    for name, node in [("start", begin), ("orchestrator", orchestrator), ("specialist", specialist),
                       ("collect", collect), ("write", write), ("review", review), ("revise", revise),
                       ("finalize", finalize)]:
        graph.add_node(name, node)
    graph.add_edge(START, "start")
    graph.add_conditional_edges("start", lambda s: "orchestrator" if s["status"] == "ok" else "finalize",
                                ["orchestrator", "finalize"])
    graph.add_conditional_edges("orchestrator", _dispatch, ["specialist", "write"])
    graph.add_edge("specialist", "collect")
    graph.add_conditional_edges("collect", _after_collect, ["orchestrator", "write"])
    graph.add_conditional_edges("write", _review_or_finalize, ["review", "finalize"])
    graph.add_conditional_edges("review", lambda s: s["next"],
                                {"revise": "revise", "agent": "orchestrator", "finalize": "finalize"})
    graph.add_edge("revise", "review")
    graph.add_edge("finalize", END)
    return graph.compile(checkpointer=checkpointer)
