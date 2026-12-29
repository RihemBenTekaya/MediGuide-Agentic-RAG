"""Chat with the agent in the terminal.

    python scripts/ask.py                                  # conversation (empty line to quit)
    python scripts/ask.py "What are the symptoms of anemia?"
"""

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from agentic.assistant import MediGuideAssistant  # noqa: E402


def show(result: dict) -> None:
    for step in result["trace"]:
        detail = {k: v for k, v in step.items() if k not in ("node", "action", "at_s")}
        print(f"  {step['at_s']:7.2f}s  {step['node']}: {step['action']}  {detail}")
    print(f"\n{result['answer']}\n")
    for n, source in enumerate(result["sources"], 1):
        print(f"  [{n}] {source['type']}: {source['title']}  {source['url']}")
    m = result["metrics"]
    print(f"\n  {m['latency_s']}s, {m['llm_calls']} model calls, "
          f"{m['input_tokens']} in / {m['output_tokens']} out tokens\n")


def main() -> None:
    assistant = MediGuideAssistant()
    if len(sys.argv) > 1:
        show(assistant.ask(" ".join(sys.argv[1:])))
        return
    while question := input("You: ").strip():
        show(assistant.ask(question))


if __name__ == "__main__":
    for stream in (sys.stdout, sys.stderr):     # Windows consoles: allow accents, Arabic and symbols
        stream.reconfigure(encoding="utf-8", errors="replace")
    main()
