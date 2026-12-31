"""Which tools the agent gets."""

from ..config import Settings
from .documents import DocumentSearch
from .medicines import search_medicines
from .sql import SqlSearch
from .web import search_web


def default_tools(settings: Settings, medicines: bool = False) -> dict:
    """source name -> function(query, llm). See base.py for the contract.

    The medicine leaflets belong to the extra agent of the multi-agent architecture."""
    documents = DocumentSearch(settings.chunks_path, settings.chroma_dir)
    sql = SqlSearch(settings.db_path)
    return {
        "documents": lambda query, llm: documents.search(query, settings.top_k),
        "sql": sql.search,
        "web": lambda query, llm: search_web(query, settings.web_results),
        **({"medicines": search_medicines} if medicines else {}),
    }
