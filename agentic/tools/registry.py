"""Which tools the agent gets."""

from ..config import Settings
from .documents import DocumentSearch
from .sql import SqlSearch
from .web import search_web


def default_tools(settings: Settings) -> dict:
    """source name -> function(query, llm). See base.py for the contract."""
    documents = DocumentSearch(settings.chunks_path, settings.chroma_dir)
    sql = SqlSearch(settings.db_path)
    return {
        "documents": lambda query, llm: documents.search(query, settings.top_k),
        "sql": sql.search,
        "web": lambda query, llm: search_web(query, settings.web_results),
    }
