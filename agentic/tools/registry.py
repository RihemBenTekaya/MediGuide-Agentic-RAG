"""Which tools the agent gets."""

from ..config import Settings
from .documents import DocumentSearch


def default_tools(settings: Settings) -> dict:
    """source name -> function(query, llm). See base.py for the contract.

    Once Hiba's work is merged, add "sql" and "web" here: the agent picks them up by itself.
    """
    documents = DocumentSearch(settings.chunks_path, settings.chroma_dir)
    return {"documents": lambda query, llm: documents.search(query, settings.top_k)}
