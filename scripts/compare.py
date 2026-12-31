"""Classic RAG vs Agentic RAG on the same questions.

    python scripts/compare.py            # about an hour on a small GPU
    python scripts/compare.py --only doc1,sql1 --out evaluation/try.jsonl

Five systems, same model, settings and document index:
    classic       one search, one model call
    agent_docs    the agent with the documents only: what the agentic part changes, at equal sources
    agent_full    the agent with documents, SQL and web: what the new sources add
    multi         the orchestrator and its specialists, with the same three sources: the other architecture
    multi_med     the same with the medicines agent, on the questions about medicines: what the extra agent adds

Each answer is saved as soon as it is ready, so an interrupted run continues where it stopped.
Delete the output file to start again. Then grade the answers in evaluation/review.json
(see scripts/report_charts.py, which makes the summary and the charts).
"""

import argparse
import dataclasses
import json
import re
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

from agentic.assistant import MediGuideAssistant  # noqa: E402
from agentic.classic import ClassicRAG  # noqa: E402
from agentic.tools.medicines import search_medicines  # noqa: E402
from agentic.config import Settings  # noqa: E402
from report_charts import body, fact_score  # noqa: E402


def save(path: Path, rows: list) -> None:
    path.write_text("".join(json.dumps(row, ensure_ascii=False) + "\n" for row in rows), encoding="utf-8")


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--only", default="", help="question ids, separated by commas")
    parser.add_argument("--out", type=Path, default=ROOT / "evaluation" / "results.jsonl")
    args = parser.parse_args()

    questions = json.loads((ROOT / "evaluation" / "questions.json").read_text(encoding="utf-8"))
    if args.only:
        questions = [q for q in questions if q["id"] in args.only.split(",")]
    rows = [json.loads(line) for line in args.out.read_text(encoding="utf-8").splitlines()] if args.out.exists() else []
    done = {(row["id"], row["system"]) for row in rows}

    full = MediGuideAssistant(Settings.from_env(architecture="single"))
    documents = full.tools["documents"]
    multi = dataclasses.replace(full.settings, architecture="multi")
    systems = {
        "classic": ClassicRAG(full.settings, llm=full.model, search=documents),
        "agent_docs": MediGuideAssistant(full.settings, llm=full.model, tools={"documents": documents}),
        "agent_full": full,
        "multi": MediGuideAssistant(multi, llm=full.model, tools=full.tools),
        "multi_med": MediGuideAssistant(multi, llm=full.model, tools={**full.tools, "medicines": search_medicines}),
    }
    asked = {"classic": lambda group: group != "medicines", "agent_docs": lambda group: "documents" in group,
             "agent_full": lambda group: group != "medicines", "multi": lambda group: True,
             "multi_med": lambda group: group == "medicines"}
    # One system after the other: asking the same question three times in a row would let the last ones
    # profit from Ollama's prompt cache.
    todo = [(q, name) for name in systems for q in questions
            if (q["id"], name) not in done and asked[name](q["group"])]
    if todo and (problems := full.warm_up()):         # loading time must not count in the first question
        sys.exit("Cannot start: " + "; ".join(problems))

    for n, (q, name) in enumerate(todo, 1):
        result = systems[name].ask(q["question"], thread_id=q["id"])        # one thread each: no shared memory
        used = sorted({s["type"] for s in result["sources"]})
        rows.append({
            "id": q["id"], "group": q["group"], "system": name, "question": q["question"],
            "answer": result["answer"], "status": result["status"], "used": used,
            "right_sources": set(q.get("needs", ["documents"])) <= set(used),
            "cited": bool(re.search(r"\[\d+\]|\bdocuments? \d", body(result["answer"]), re.IGNORECASE)),
            "metrics": result["metrics"], "sources": result["sources"], "trace": result["trace"],
            "model": full.settings.model})
        save(args.out, rows)
        print(f"{n}/{len(todo)} {q['id']:6} {name:11} {result['metrics']['latency_s']:6.1f}s "
              f"calls={result['metrics']['llm_calls']} facts={fact_score(result['answer'], q['facts']):.2f} {result['status']} {used}", flush=True)


if __name__ == "__main__":
    for stream in (sys.stdout, sys.stderr):
        stream.reconfigure(encoding="utf-8", errors="replace")
    main()
