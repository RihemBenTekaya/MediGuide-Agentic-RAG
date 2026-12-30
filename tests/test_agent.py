"""The agent: tool choice and chaining, limits, memory, failures."""

from agentic.assistant import MediGuideAssistant
from agentic.config import Settings
from fake_llm import FakeLLM, call


def source(kind, name):
    return {"type": kind, "key": f"{kind}:{name}", "title": name, "content": f"about {name}", "url": "", "query": name}


def fake_tool(kind):
    return lambda query, llm: [source(kind, query)]


ALL = {kind: fake_tool(kind) for kind in ("documents", "sql", "web")}


def make(llm, tools=ALL, **settings):
    # Reflection and the scope check have their own tests in test_guardrails.py: off here, for simple call counts.
    return MediGuideAssistant(Settings(**{"reflection": False, "scope_check": False, **settings}), llm=llm, tools=tools)


def test_searches_then_answers_with_sources():
    llm = FakeLLM(agent=[call("search_documents", "anemia"), "Tiredness is common [1]."])
    result = make(llm).ask("What are the symptoms of anemia?")
    assert result["status"] == "ok" and result["answer"].startswith("Tiredness is common [1].")
    assert [s["type"] for s in result["sources"]] == ["documents"]
    assert result["metrics"]["llm_calls"] == 2


def test_chains_two_tools_and_numbers_sources():
    llm = FakeLLM(agent=[call("search_documents", "anemia"), call("query_database", "hematologist"),
                         "See [1] and [2], not [7]."])
    result = make(llm).ask("Symptoms of anemia and a doctor in Sousse?")
    assert [s["type"] for s in result["sources"]] == ["documents", "sql"]
    assert "See [1] and [2], not." in result["answer"]          # [7] points to nothing: removed
    assert "[2] (sql)" in llm.log[-1][1][-1].content            # the model saw the numbered evidence


def test_only_existing_tools_are_offered():
    llm = FakeLLM(agent=[call("query_database", "doctors"), call("search_documents", "anemia"), "Done [1]."])
    result = make(llm, tools={"documents": fake_tool("documents")}).ask("Which doctor treats anemia?")
    assert llm.log[0][2] == ["search_documents"]
    assert any(step["action"] == "unknown_tool" for step in result["trace"])
    assert result["status"] == "ok"


def test_answer_from_memory_is_rejected_once():
    llm = FakeLLM(agent=["I know this.", call("search_documents", "anemia"), "Now grounded [1]."])
    result = make(llm).ask("What is anemia?")
    assert any(step["action"] == "answer_without_search_rejected" for step in result["trace"])
    assert result["answer"].startswith("Now grounded")


def test_model_that_never_searches_does_not_get_to_guess():
    result = make(FakeLLM(agent=["I know this."])).ask("What is anemia?")
    assert result["status"] == "no_result" and "won't guess" in result["answer"]


def test_nothing_found_and_tool_error_are_not_invented():
    def broken(query, llm):
        raise ConnectionError("no network")

    for tool in (lambda query, llm: [], broken):
        llm = FakeLLM(agent=[call("search_web", "x"), "Invented answer."])
        result = make(llm, tools={"web": tool}).ask("Quelles sont les nouvelles sur le diabète ?")
        assert result["status"] == "no_result" and "deviner" in result["answer"]
        assert ("no network" in result["answer"]) == (tool is broken)


def test_step_limit_stops_the_loop():
    llm = FakeLLM(agent=[call("search_documents", "again")])
    result = make(llm, max_agent_steps=3).ask("What is anemia?")
    assert result["metrics"]["calls_by_step"] == {"agent": 3, "answer": 1}
    assert result["answer"].startswith("Written from evidence")


def test_call_budget_is_never_exceeded():
    llm = FakeLLM(agent=[call("search_documents", "again")])
    result = make(llm, max_llm_calls=3, max_agent_steps=10).ask("What is anemia?")
    assert result["metrics"]["llm_calls"] <= 3 and result["status"] == "ok"


def test_follow_up_sees_the_conversation():
    llm = FakeLLM(agent=[call("query_database", "hematologists in Tunis"), "Two in Tunis [1].",
                         call("query_database", "hematologists in Sousse"), "One in Sousse [1]."])
    assistant = make(llm)
    assistant.ask("Which hematologists are in Tunis?", thread_id="a")
    second = assistant.ask("And in Sousse?", thread_id="a")
    seen = [m.content for m in llm.log[2][1]]
    assert "Which hematologists are in Tunis?" in seen and "Two in Tunis [1]." in seen
    assert [s["title"] for s in second["sources"]] == ["hematologists in Sousse"]   # sources reset per question
    assistant.ask("And in Sfax?", thread_id="other")
    assert "Two in Tunis [1]." not in [m.content for m in llm.log[-1][1]]


def test_off_topic():
    result = make(FakeLLM(agent=["OUT_OF_SCOPE"])).ask("Give me a couscous recipe")
    assert result["status"] == "out_of_scope" and result["metrics"]["llm_calls"] == 1


def test_tool_call_written_as_text_is_recovered():
    llm = FakeLLM(agent=['{"name": "search_documents", "parameters": {"query": "anemia"}}', "Done [1]."])
    result = make(llm).ask("What is anemia?")
    assert result["status"] == "ok" and result["sources"][0]["title"] == "anemia"


def test_model_down_gives_a_clear_message():
    class Down(FakeLLM):
        def _generate(self, *args, **kwargs):
            raise ConnectionError("refused")

    result = make(Down()).ask("What is anemia?")
    assert result["status"] == "error" and "ollama serve" in result["answer"]
