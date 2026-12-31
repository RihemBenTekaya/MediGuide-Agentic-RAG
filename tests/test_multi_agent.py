"""The orchestrator and its specialists, the medicines agent, and the MCP server."""

import json
import sys
from pathlib import Path

import pytest
import requests

from agentic.llm import LLMClient, Meter
from agentic.tools import medicines
from fake_llm import FakeLLM
from test_agent import ALL, fake_tool, make


def plan(**tasks):
    return json.dumps(tasks)


def ask(llm, question="What is anemia?", tools=ALL, thread="t", **settings):
    return make(llm, tools=tools, architecture="multi", **settings).ask(question, thread_id=thread)


def test_orchestrator_calls_only_the_chosen_specialists():
    llm = FakeLLM(orchestrator=[plan(documents="Symptoms of anemia", sql="Hematologists in Sousse")])
    result = ask(llm)
    assert result["status"] == "ok" and result["answer"].startswith("Written from evidence [1].")
    assert [s["type"] for s in result["sources"]] == ["documents", "sql"]
    # The documents specialist writes a query; the SQL one passes its task on.
    assert [s["query"] for s in result["sources"]] == ["query", "Hematologists in Sousse"]
    assert result["metrics"]["calls_by_step"] == {"orchestrator": 1, "documents": 1, "writer": 1}


def test_a_specialist_sees_only_its_task():
    llm = FakeLLM(orchestrator=[plan(web="Recent malaria news")])
    ask(llm, "A long question about malaria and me")
    seen = next(messages for tag, messages, _ in llm.log if tag == "SPECIALIST")
    assert "Recent malaria news" in seen[-1].content and "about malaria and me" not in seen[-1].content


def test_specialist_reformulates_then_orchestrator_tries_another():
    llm = FakeLLM(orchestrator=[plan(documents="Doctors in Paris"), plan(web="Doctors in Paris")],
                  specialist=["one", "two", "three"])
    result = ask(llm, tools={**ALL, "documents": lambda query, llm: []})
    searches = [(step["tool"], step["query"]) for step in result["trace"] if step["action"] == "search"]
    assert searches == [("search_documents", "one"), ("search_documents", "two"), ("search_web", "three")]
    assert [s["type"] for s in result["sources"]] == ["web"]


def test_one_broken_specialist_does_not_stop_the_others():
    def broken(query, llm):
        raise ConnectionError("no network")

    llm = FakeLLM(orchestrator=[plan(documents="Anemia", web="Anemia news")])
    result = ask(llm, tools={**ALL, "web": broken})
    assert result["status"] == "ok" and [s["type"] for s in result["sources"]] == ["documents"]
    assert sum(step["action"] == "error" for step in result["trace"]) == 2
    nothing = ask(FakeLLM(orchestrator=[plan(web="Anemia news")]), tools={"web": broken})
    assert nothing["status"] == "no_result" and "no network" in nothing["answer"]


def test_unreadable_plan_falls_back_to_the_documents():
    result = ask(FakeLLM(orchestrator=["I would ask the documents."]))
    assert [s["type"] for s in result["sources"]] == ["documents"]


def test_incomplete_answer_goes_back_to_the_orchestrator():
    llm = FakeLLM(orchestrator=[plan(documents="Anemia"), plan(sql="Doctor for anemia")],
                  review=[json.dumps({"grounded": True, "safe": True, "complete": False, "problem": "No doctor given"}),
                          '{"ok": true}'])
    result = ask(llm, reflection=True)
    assert [s["type"] for s in result["sources"]] == ["documents", "sql"]
    second = [messages for tag, messages, _ in llm.log if tag == "ORCHESTRATOR"][1]
    assert "No doctor given" in second[-1].content


def test_budget_guardrails_and_memory():
    everything = plan(documents="Anemia", sql="Doctors", web="Anemia news")
    assert ask(FakeLLM(orchestrator=[everything]), max_llm_calls=4)["metrics"]["llm_calls"] <= 4
    stopped = ask(FakeLLM(), "I am having chest pain")
    assert stopped["status"] == "emergency" and stopped["metrics"]["llm_calls"] == 0
    llm = FakeLLM(orchestrator=[plan(sql="Hematologists in Sousse")])
    assistant = make(llm, architecture="multi")
    assistant.ask("Which doctor in Sousse treats anemia?", thread_id="a")
    second = assistant.ask("And in Tunis?", thread_id="a")
    assert "Which doctor in Sousse treats anemia?" in [
        messages for tag, messages, _ in llm.log if tag == "ORCHESTRATOR"][-1][-1].content
    assert len(second["sources"]) == 1          # sources are reset for each question


# --- Medicines agent ---

LABELS = [
    {"set_id": "combo", "openfda": {"generic_name": ["SITAGLIPTIN AND METFORMIN"]}, "adverse_reactions": ["combo"]},
    {"set_id": "plain", "openfda": {"generic_name": ["METFORMIN"]}, "adverse_reactions": ["Diarrhea,  nausea."],
     "dosage_and_administration": ["500 mg twice a day"],
     "drug_interactions": ["x" * 3000 + " carbonic inhibitors " + "y" * 3000]},
]


@pytest.fixture
def openfda(monkeypatch):
    sent = []

    class Reply:
        status_code, ok = 200, True

        def json(self):
            return {"results": LABELS}

    def get(url, params, timeout):
        sent.append(params["search"])
        reply = Reply()
        if "unknown" in params["search"]:
            reply.status_code, reply.ok = 404, False
        return reply

    monkeypatch.setattr(medicines.requests, "get", get)
    return sent


def lookup(query="?", **found):
    return medicines.search_medicines(query, LLMClient(FakeLLM(medicine=[json.dumps(found)]), Meter(), 3))


def test_medicine_leaflet_sections_without_dosage(openfda):
    sources = lookup(medicines=["metformin"], topic="side_effects")
    assert [s["content"] for s in sources] == ["Diarrhea, nausea."]          # the plain medicine, not the combination
    assert "plain" in sources[0]["url"]
    for topic in medicines.SECTIONS:
        assert all("500 mg" not in s["content"] for s in lookup(medicines=["metformin"], topic=topic))


def test_medicine_names(openfda):
    lookup(medicines=["Paracetamol"], topic="uses")
    assert "acetaminophen" in openfda[-1]
    lookup("I am Sami and I take it", medicines=['metformin" OR x:"'], topic="uses")
    assert openfda[-1].count('"') == 4 and "Sami" not in openfda[-1]        # no injection, no personal data
    assert lookup(medicines=[], topic="uses") == lookup(medicines=["unknown"], topic="uses") == []


def test_interaction_shows_the_part_about_the_other_medicine(openfda):
    sources = lookup(medicines=["metformin", "carbonic"], topic="interactions")
    assert "carbonic inhibitors" in sources[0]["content"] and len(sources[0]["content"]) < 800


def test_openfda_down(monkeypatch):
    def down(*args, **kwargs):
        raise requests.ConnectionError("refused")

    monkeypatch.setattr(medicines.requests, "get", down)
    with pytest.raises(ConnectionError, match="unavailable"):
        lookup(medicines=["metformin"], topic="uses")


def test_only_the_multi_agent_has_the_medicines_agent():
    from agentic.assistant import MediGuideAssistant
    from agentic.config import Settings
    assert "medicines" not in MediGuideAssistant(Settings(), llm=FakeLLM()).tools
    assert "medicines" in MediGuideAssistant(Settings(architecture="multi"), llm=FakeLLM()).tools
    assert fake_tool("medicines")("x", None)[0]["type"] == "medicines"


# --- MCP ---

def test_mcp_server_over_stdio(tmp_path):
    """A real client starts the real server. Doctors: the database is missing, so no model is needed to get a reply."""
    import anyio
    from mcp import Client
    from mcp.client.stdio import StdioServerParameters

    server = StdioServerParameters(
        command=sys.executable, args=[str(Path(__file__).resolve().parent.parent / "mcp_server.py")],
        env={"DB_PATH": str(tmp_path / "none.db"), "PYTHONIOENCODING": "utf-8"})

    async def talk():
        async with Client(server) as client:
            names = {tool.name for tool in (await client.list_tools()).tools}
            return names, await client.call_tool("query_doctors", {"request": "Doctors in Sousse"})

    names, reply = anyio.run(talk)
    assert names == {"search_medical_documents", "query_doctors", "search_web", "medicine_leaflet"}
    assert reply.is_error and "Database not found" in reply.content[0].text
