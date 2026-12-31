"""A scripted chat model: the tests run the agent without any model server.

They check the plumbing (tool choice handling, loops, limits, memory), not the quality of answers.
"""

import re
from typing import Any

from langchain_core.language_models.chat_models import BaseChatModel
from langchain_core.messages import AIMessage
from langchain_core.outputs import ChatGeneration, ChatResult


def call(name: str, query: str) -> AIMessage:
    return AIMessage(content="", tool_calls=[{"name": name, "args": {"query": query}, "id": f"{name}:{query}"}])


class FakeLLM(BaseChatModel):
    """`agent`, `answer`, `review` and `revise` are lists of replies, used in order (the last one repeats)."""

    script: Any = None
    log: list = []

    def __init__(self, agent=("Grounded answer [1].",), answer=("Written from evidence [1].",),
                 review=("{}",), revise=("Corrected answer [1].",), scope=("YES",), orchestrator=("{}",),
                 specialist=("query",), medicine=("{}",)):
        super().__init__(script={"AGENT": list(agent), "ANSWER": list(answer),
                                 "REVIEW": list(review), "REVISE": list(revise),
                                 "SCOPE": list(scope), "ORCHESTRATOR": list(orchestrator),
                                 "SPECIALIST": list(specialist), "MEDICINE": list(medicine)}, log=[])

    @property
    def _llm_type(self) -> str:
        return "fake"

    def bind_tools(self, tools, **kwargs):
        return self.bind(tools=[t.name for t in tools])

    def _generate(self, messages, stop=None, run_manager=None, **kwargs):
        tag = re.match(r"\[(\w+)\]", messages[0].content).group(1)
        self.log.append((tag, list(messages), kwargs.get("tools")))
        replies = self.script[tag]
        reply = replies.pop(0) if len(replies) > 1 else replies[0]
        message = (AIMessage(content=reply.content, tool_calls=reply.tool_calls)
                   if isinstance(reply, AIMessage) else AIMessage(content=reply))
        message.usage_metadata = {"input_tokens": 10, "output_tokens": 5, "total_tokens": 15}
        return ChatResult(generations=[ChatGeneration(message=message)])
