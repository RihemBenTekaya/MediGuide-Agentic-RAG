"""The contract every tool follows, so that each of us can build a part alone.

A tool is a function:   search(query: str, llm: LLMClient) -> list[Source]

- query: what the agent is looking for, in plain language.
- llm:   the model client of the current question. The SQL tool needs it to write its query,
         with llm.chat(system_prompt, user_prompt, "sql_generation"). Other tools ignore it.
         Calls made through it are counted, which the classic-vs-agentic comparison needs.
- returns a list of sources, [] when nothing is found.
- raises an exception with a readable message when it cannot work (no network, no index, bad query).
"""

from typing import TypedDict


class Source(TypedDict):
    type: str       # "documents", "sql", "web" or "medicines"
    key: str        # unique id, used to drop duplicates
    title: str
    content: str    # the text the agent reads
    url: str        # "" when there is none
    query: str      # the search text or SQL that produced it


def number_sources(sources: list) -> list:
    """Drop duplicates, keep discovery order. Position + 1 is the citation number [n]."""
    unique = {}
    for source in sources:
        unique.setdefault(source["key"], source)
    return list(unique.values())
