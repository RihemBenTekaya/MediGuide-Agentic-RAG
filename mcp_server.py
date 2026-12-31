"""MediGuide tools as an MCP server, for any MCP client ,

    python mcp_server.py        # talks over stdin/stdout: it is started by the client, not by hand

The four tools of the agents are exposed as they are, with their protections (read-only SQL, no dosage).
Only query_doctors and medicine_leaflet need the language model.
"""

import contextlib
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))

from mcp.server import MCPServer  # noqa: E402
from mcp.server.mcpserver.exceptions import ToolError  # noqa: E402

from agentic.config import Settings  # noqa: E402
from agentic.llm import LLMClient, Meter, build_chat_model  # noqa: E402
from agentic.tools.registry import default_tools  # noqa: E402

settings = Settings.from_env()
tools = default_tools(settings, medicines=True)
server = MCPServer("MediGuide", instructions="Educational health information. Not a diagnosis. "
                                             "The doctors in the directory are fictional.")


def run(source: str, query: str) -> list[dict]:
    llm = LLMClient(build_chat_model(settings), Meter(), max_calls=3)
    with contextlib.redirect_stdout(sys.stderr):        # stdout belongs to the MCP protocol
        try:
            found = tools[source](query, llm)
        except Exception as error:      # any other exception reaches the client without its message
            raise ToolError(str(error)) from error
    return [{key: item[key] for key in ("title", "content", "url", "query")} for item in found]


@server.tool()
def search_medical_documents(query: str) -> list[dict]:
    """Search the MedQuAD medical corpus (NIH): definitions, symptoms, causes, treatments, prevention."""
    return run("documents", query)


@server.tool()
def query_doctors(request: str) -> list[dict]:
    """Ask the directory of fictional Tunisian doctors in plain language. The SQL used is returned in `query`."""
    return run("sql", request)


@server.tool()
def search_web(query: str) -> list[dict]:
    """Search the web for recent health information."""
    return run("web", query)


@server.tool()
def medicine_leaflet(request: str) -> list[dict]:
    """Uses, side effects, interactions or warnings of a named medicine, from its official US leaflet. Never a dose."""
    return run("medicines", request)


if __name__ == "__main__":
    server.run()
