"""The classic RAG baseline and the web interface, without any model."""

from pathlib import Path

import pytest
from streamlit.testing.v1 import AppTest

from agentic import assistant as assistant_module
from agentic.classic import ClassicRAG
from agentic.config import Settings
from fake_llm import FakeLLM, call
from test_agent import ALL, make

APP = str(Path(__file__).resolve().parent.parent / "app" / "streamlit_app.py")


class ClassicLLM(FakeLLM):
    """The classic prompts have no [TAG]."""

    def _generate(self, messages, **kwargs):
        messages[0].content = "[ANSWER]" + messages[0].content
        return super()._generate(messages, **kwargs)


def test_classic_makes_one_search_and_one_call():
    llm, steps = ClassicLLM(), []
    result = ClassicRAG(Settings(), llm=llm, search=ALL["documents"]).ask("What is anemia?", on_step=steps.append)
    assert result["status"] == "ok" and result["metrics"]["llm_calls"] == 1
    assert "about What is anemia?" in llm.log[0][1][-1].content
    assert steps == result["trace"] and [s["action"] for s in steps] == ["search", "written"]


def test_steps_are_reported_live_and_only_once():
    llm = FakeLLM(agent=[call("search_documents", "anemia"), "Tiredness [1]."])
    assistant = make(llm)
    for _ in range(2):          # same thread: the trace of the first question must not come back
        steps = []
        assert assistant.ask("What is anemia?", on_step=steps.append)["trace"] == steps


def test_warm_up_reports_problems():
    def broken(query, llm):
        raise FileNotFoundError("no index")

    assert make(FakeLLM(), tools={}).model is not None
    assistant = make(ClassicLLM(), tools={"documents": broken})
    assert any("no index" in problem for problem in assistant.warm_up())


@pytest.fixture
def app(monkeypatch):
    import streamlit as st

    class Fake(assistant_module.MediGuideAssistant):
        def __init__(self, settings, llm=None, tools=None):
            llm = llm or FakeLLM(agent=[call("query_database", "hematologist"), "Dr X [1]."],
                                 orchestrator=['{"documents": "Anemia", "sql": "Hematologists"}'])
            super().__init__(Settings(reflection=False, scope_check=False, architecture=settings.architecture),
                             llm=llm, tools=tools or ALL)

        def warm_up(self):
            return []

    monkeypatch.setattr(assistant_module, "MediGuideAssistant", Fake)
    st.cache_resource.clear()
    yield AppTest.from_file(APP, default_timeout=30).run()
    st.cache_resource.clear()


def test_app_answers_and_shows_steps_and_sources(app):
    assert not app.exception
    app.chat_input[0].set_value("Which doctor treats anemia?").run()
    assert not app.exception
    assert any("Dr X [1]" in m.value and "fictional" in m.value for m in app.markdown)
    assert [e.label for e in app.expander if e.label != "Done"] == ["Sources (1)", "Steps"]
    assert any("Searched the doctor directory" in t.value for t in app.text)


def test_app_shows_emergencies_and_can_start_over(app):
    app.chat_input[0].set_value("I am having chest pain").run()
    assert any("190" in e.value for e in app.error)
    next(b for b in app.button if b.label == "New conversation").click().run()
    assert not app.error and not app.exception


def test_app_multi_agent_mode(app):
    app.radio[0].set_value("Agentic RAG (multi-agent)").run()
    app.chat_input[0].set_value("What is anemia, and who treats it?").run()
    assert not app.exception
    assert any("Orchestrator delegates" in t.value and "Hematologists" in t.value for t in app.text)
    assert "Sources (2)" in [e.label for e in app.expander]
