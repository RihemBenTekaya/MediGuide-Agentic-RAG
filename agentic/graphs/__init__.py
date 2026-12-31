from .multi import build_multi_agent_graph
from .single import build_agent_graph

GRAPHS = {"single": build_agent_graph, "multi": build_multi_agent_graph}

__all__ = ["GRAPHS", "build_agent_graph", "build_multi_agent_graph"]
