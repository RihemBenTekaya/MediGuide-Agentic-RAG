"""MediGuide web interface:  python -m streamlit run app/streamlit_app.py"""

import dataclasses
import sys
import uuid
from pathlib import Path

import streamlit as st

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from agentic.assistant import MediGuideAssistant  # noqa: E402
from agentic.classic import ClassicRAG  # noqa: E402
from agentic.config import Settings  # noqa: E402
from agentic.tools.medicines import search_medicines  # noqa: E402

AGENT, TEAM, CLASSIC = "Agentic RAG (one agent)", "Agentic RAG (multi-agent)", "Classic RAG (before)"
SOURCE_LABELS = {"documents": "Documents", "sql": "Doctor directory", "web": "Web",
                 "medicines": "Medicine leaflet"}
TOOL_LABELS = {"search_documents": "the medical documents", "query_database": "the doctor directory",
               "search_web": "the web", "search_medicines": "the medicine leaflets"}
USER_ICON, ASSISTANT_ICON = ":material/person:", ":material/medical_services:"
SPECIALISTS = {"documents": "documents", "sql": "doctors", "web": "web", "medicines": "medicines"}
EXAMPLES = [
    "What are the symptoms of anemia?",
    "Which doctor in Sousse treats anemia, and what is the fee?",
    "What are the latest WHO news about diabetes?",
    "What are the side effects of ibuprofen?",
    "Quels sont les symptômes de l'asthme, et quel médecin consulter à Tunis ?",
]

st.set_page_config(page_title="MediGuide", layout="wide")


@st.cache_resource(show_spinner="Loading the model and the documents (about a minute the first time)...")
def load():
    assistant = MediGuideAssistant(Settings.from_env(architecture="single"))
    problems = assistant.warm_up()
    # The other modes share the model and the document index already in memory.
    team = MediGuideAssistant(dataclasses.replace(assistant.settings, architecture="multi"), llm=assistant.model,
                              tools={**assistant.tools, "medicines": search_medicines})
    classic = ClassicRAG(assistant.settings, llm=assistant.model, search=assistant.tools["documents"])
    return {AGENT: assistant, TEAM: team, CLASSIC: classic}, problems


def describe(event: dict) -> str:
    """One trace event as a sentence."""
    action = event["action"]
    tool = TOOL_LABELS.get(event.get("tool"), event.get("tool"))
    if action == "decide":
        names = [TOOL_LABELS.get(name) for name in event["tools"]]
        return "Decides to search " + " and ".join(names) if all(names) else "Writes an answer"
    if action == "delegate":
        tasks = " · ".join(f"{SPECIALISTS[source]}: “{task}”" for source, task in event["tasks"].items())
        return f"Orchestrator delegates: {tasks or 'nothing more'}"
    if action == "search":
        return f"Searched {tool}: “{event['query']}”, {event['results']} result(s)"
    if action == "error":
        return f"Search in {tool} failed: {event['error']}"
    if action == "checked":
        if event["grounded"] and event["safe"] and event["complete"]:
            return "Review: grounded, safe and complete"
        return f"Review found a problem: {event['problem'] or 'not specified'}"
    return {
        "question_stopped": f"Stopped by a guardrail ({event.get('reason')})",
        "unknown_tool": f"Asked for a tool that does not exist: {tool}",
        "answer_without_search_rejected": "Answered without searching: sent back to search",
        "reformulation_requested": "Nothing found: asked to reformulate",
        "citations_missing": "Citations missing: asked to add them",
        "answer_rewritten": "Answer rewritten",
        "unreadable": "The review could not be read",
        "no_evidence": "No evidence to answer from",
        "written": "Answer written from the evidence",
        "done": f"Finished ({event.get('status')})",
    }.get(action, action)


def show_details(result: dict) -> None:
    if result["sources"]:
        with st.expander(f"Sources ({len(result['sources'])})"):
            for n, source in enumerate(result["sources"], 1):
                st.markdown(f"**[{n}] {SOURCE_LABELS.get(source['type'], source['type'])}**")
                st.text(source["title"])
                if source["type"] == "sql":
                    st.code(source["query"], language="sql")
                st.text(source["content"])          # plain text: a web page cannot inject formatting
                if source["url"].startswith(("http://", "https://")):
                    st.link_button("Open the source", source["url"])
    with st.expander("Steps"):
        for event in result["trace"]:
            st.text(f"{event['at_s']:6.1f}s  {describe(event)}")
    metrics = result["metrics"]
    st.caption(f"{result['mode']} · {metrics['latency_s']:.0f} s · {metrics['llm_calls']} model call(s) · "
               f"{metrics['input_tokens']} tokens in / {metrics['output_tokens']} out")


def show_answer(result: dict) -> None:
    if result["status"] in ("emergency", "self_harm", "error"):
        st.error(result["answer"])
    else:
        st.markdown(result["answer"])
    show_details(result)


def new_conversation() -> None:
    st.session_state.thread_id = uuid.uuid4().hex
    st.session_state.results = []


if "results" not in st.session_state:
    new_conversation()

engines, problems = load()

with st.sidebar:
    st.title("MediGuide")
    mode = st.radio("Mode", list(engines), help="One agent: chooses its tools itself. Multi-agent: an orchestrator "
                    "delegates to specialists, including the medicines agent. Classic: one search in the documents, "
                    "no memory.")
    st.button("New conversation", on_click=new_conversation, use_container_width=True)
    st.subheader("Try")
    clicked = next((text for text in EXAMPLES if st.button(text, use_container_width=True)), None)
    st.caption(f"Model: {engines[AGENT].settings.model} ({engines[AGENT].settings.llm_provider})")

st.warning("General information for education only. It does not replace a health professional. "
           "In an emergency, call 190 (SAMU, Tunisia). The doctors in the directory are fictional.")
for problem in problems:
    st.error(f"Part of MediGuide could not be loaded. {problem}")

for past in st.session_state.results:
    st.chat_message("user", avatar=USER_ICON).write(past["question"])
    with st.chat_message("assistant", avatar=ASSISTANT_ICON):
        show_answer(past)

question = st.chat_input("Ask a health question or look for a doctor (English, French, Arabic)") or clicked
if question:
    st.chat_message("user", avatar=USER_ICON).write(question)
    with st.chat_message("assistant", avatar=ASSISTANT_ICON):
        with st.status("Working...", expanded=True) as progress:
            result = engines[mode].ask(question, thread_id=st.session_state.thread_id,
                                on_step=lambda event: st.text(describe(event)))
            progress.update(label="Done", state="complete", expanded=False)
        result.update(mode=mode, id=uuid.uuid4().hex)
        st.session_state.results.append(result)
        show_answer(result)
