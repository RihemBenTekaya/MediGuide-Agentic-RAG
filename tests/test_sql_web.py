"""SQL and web tools, without any model or network."""

import sqlite3

import pytest
from ddgs.exceptions import DDGSException

from agentic.tools import web
from agentic.tools.base import Source
from agentic.tools.sql import SqlSearch
from db.seed import build


class ScriptedLLM:
    """Returns the given SQL replies one after another."""

    def __init__(self, *replies):
        self.replies, self.requests = list(replies), []

    def chat(self, system, user, purpose):
        self.requests.append(user)
        return self.replies.pop(0)


@pytest.fixture
def database(tmp_path):
    build(tmp_path / "clinic.db")
    return SqlSearch(str(tmp_path / "clinic.db"))


def test_join_finds_the_doctor_for_a_condition(database):
    sql = ("SELECT d.name, d.city FROM doctors d JOIN conditions c ON c.specialty_id = d.specialty_id "
           "WHERE c.name = 'Anemia' AND d.city = 'Sousse'")
    [result] = database.search("anemia doctor in Sousse", ScriptedLLM(f"```sql\n{sql};\n```"))
    assert set(Source.__annotations__) <= set(result)
    assert "Sousse" in result["content"] and result["query"] == sql


def test_average_fee(database):
    sql = ("SELECT AVG(d.fee_tnd) FROM doctors d JOIN specialties s ON s.id = d.specialty_id "
           "WHERE s.name = 'Cardiology'")
    [result] = database.search("average cardiology fee", ScriptedLLM(sql))
    assert result["content"].endswith("88.0")


@pytest.mark.parametrize("sql", ["DELETE FROM doctors", "DROP TABLE doctors", "UPDATE doctors SET fee_tnd = 1"])
def test_writes_are_refused(database, sql):
    with pytest.raises(PermissionError):
        database.search("remove them", ScriptedLLM(sql))


def test_connection_itself_is_read_only(database):
    with pytest.raises(sqlite3.OperationalError, match="readonly"):
        database._run("DELETE FROM doctors")


def test_one_retry_with_the_error(database):
    llm = ScriptedLLM("SELECT nom FROM doctors", "SELECT name FROM doctors LIMIT 1")
    assert database.search("a doctor", llm) and "no such column" in llm.requests[1]
    with pytest.raises(ValueError, match="failed twice"):
        database.search("a doctor", ScriptedLLM("SELECT x FROM doctors", "SELECT y FROM doctors"))


def test_nothing_found_in_sql(database):
    assert database.search("q", ScriptedLLM("SELECT name FROM doctors WHERE city = 'Paris'")) == []
    assert database.search("q", ScriptedLLM("SELECT AVG(fee_tnd) FROM doctors WHERE city = 'Paris'")) == []


def fake_ddgs(monkeypatch, outcome):
    """outcome: the results or the error of every engine, or a dict engine -> outcome."""
    class Fake:
        def __init__(self, **kwargs):
            pass

        def text(self, query, max_results, backend):
            result = outcome[backend] if isinstance(outcome, dict) else outcome
            if isinstance(result, Exception):
                raise result
            return result

    monkeypatch.setattr(web, "DDGS", Fake)


def test_web_results_have_title_and_url(monkeypatch):
    fake_ddgs(monkeypatch, [{"title": "WHO", "href": "https://who.int", "body": "text"},
                            {"title": "", "href": "https://x.org", "body": "no title"}])
    [result] = web.search_web("anemia")
    assert result["url"] == "https://who.int" and set(Source.__annotations__) <= set(result)


def test_web_no_result_and_no_network(monkeypatch):
    fake_ddgs(monkeypatch, DDGSException("No results found."))
    assert web.search_web("zzz") == []
    fake_ddgs(monkeypatch, DDGSException("connection refused"))
    with pytest.raises(ConnectionError, match="unavailable"):
        web.search_web("anemia")


def test_web_tries_the_next_engine(monkeypatch):
    nothing, page = DDGSException("No results found."), {"title": "WHO", "href": "https://who.int", "body": "text"}
    fake_ddgs(monkeypatch, {"bing": nothing, "yahoo": DDGSException("timed out"), "brave": [page]})
    assert web.search_web("malaria")[0]["title"] == "WHO"
