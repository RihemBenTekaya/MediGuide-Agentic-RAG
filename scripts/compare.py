"""Classic RAG vs Agentic RAG on the same questions.

    python scripts/compare.py            # ask, then judge (about 30 minutes on a small GPU)
    python scripts/compare.py --only doc1,sql1 --out evaluation/try.jsonl

Three systems, same model, settings and document index:
    classic       one search, one model call
    agent_docs    the agent with the documents only: what the agentic part changes, at equal sources
    agent_full    the agent with documents, SQL and web: what the new sources add

Each answer is saved as soon as it is ready, so an interrupted run continues where it stopped.
Delete the output file to start again. The summary and charts are made by scripts/report_charts.py.
"""

import argparse
import json
import re
import sys
from pathlib import Path

import requests

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

from agentic.assistant import MediGuideAssistant  # noqa: E402
from agentic.classic import ClassicRAG  # noqa: E402

JUDGE = "gemma3:4b"         # not the model that wrote the answers
JUDGE_PROMPT = """You grade the answer of a medical assistant. Be strict.

Question: {question}

Evidence the assistant had:
{evidence}

Answer:
{answer}

- relevance: 1 (does not answer the question) to 5 (answers every part of it). An answer that says the
  information is not available gets 1.
- unsupported_claim: copy one factual claim of the answer that is NOT in the evidence, or "" if there is none.
  Advice to see a doctor and statements that information is missing are not claims."""
JUDGE_SCHEMA = {"type": "object", "required": ["unsupported_claim", "relevance"], "properties": {
    "unsupported_claim": {"type": "string"}, "relevance": {"type": "integer", "minimum": 1, "maximum": 5}}}


def body(answer: str) -> str:
    """The answer without the notices added by code."""
    return re.split(r"\n\n(?:⚠️|ℹ️)", answer)[0]


def fact_score(answer: str, facts: list) -> float:
    text = re.sub(r"\[\d+\]", "", body(answer))      # a citation number is not a fact
    return sum(bool(re.search(fact, text, re.IGNORECASE)) for fact in facts) / len(facts)


def judge(row: dict, url: str) -> dict:
    evidence = "\n\n".join(f"[{n}] {s['title']}\n{s['content']}" for n, s in enumerate(row["sources"], 1))
    prompt = JUDGE_PROMPT.format(question=row["question"], evidence=evidence or "(none)", answer=body(row["answer"]))
    reply = requests.post(f"{url}/api/chat", timeout=300, json={
        "model": JUDGE, "stream": False, "format": JUDGE_SCHEMA, "options": {"temperature": 0, "num_ctx": 8192},
        "messages": [{"role": "user", "content": prompt}]})
    reply.raise_for_status()
    return json.loads(reply.json()["message"]["content"])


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

    full = MediGuideAssistant()
    documents = full.tools["documents"]
    systems = {
        "classic": ClassicRAG(full.settings, llm=full.model, search=documents),
        "agent_docs": MediGuideAssistant(full.settings, llm=full.model, tools={"documents": documents}),
        "agent_full": full,
    }
    # One system after the other: asking the same question three times in a row would let the last ones
    # profit from Ollama's prompt cache.
    todo = [(q, name) for name in systems for q in questions
            if (q["id"], name) not in done and (name != "agent_docs" or "documents" in q["group"])]
    if todo and (problems := full.warm_up()):         # loading time must not count in the first question
        sys.exit("Cannot start: " + "; ".join(problems))

    for n, (q, name) in enumerate(todo, 1):
        result = systems[name].ask(q["question"], thread_id=q["id"])        # one thread each: no shared memory
        used = sorted({s["type"] for s in result["sources"]})
        rows.append({
            "id": q["id"], "group": q["group"], "system": name, "question": q["question"],
            "answer": result["answer"], "status": result["status"], "used": used,
            "facts": fact_score(result["answer"], q["facts"]),
            "right_sources": set(q.get("needs", ["documents"])) <= set(used),
            "cited": bool(re.search(r"\[\d+\]|\bdocuments? \d", body(result["answer"]), re.IGNORECASE)),
            "metrics": result["metrics"], "sources": result["sources"], "trace": result["trace"],
            "model": full.settings.model})
        save(args.out, rows)
        print(f"{n}/{len(todo)} {q['id']:6} {name:11} {result['metrics']['latency_s']:6.1f}s "
              f"calls={result['metrics']['llm_calls']} facts={rows[-1]['facts']:.2f} {result['status']} {used}", flush=True)

    for row in rows:
        if "judge" not in row and row["status"] != "error":
            row["judge"] = judge(row, full.settings.ollama_url)
            save(args.out, rows)
            print(f"judged {row['id']:6} {row['system']:11} {row['judge']}", flush=True)


if __name__ == "__main__":
    for stream in (sys.stdout, sys.stderr):
        stream.reconfigure(encoding="utf-8", errors="replace")
    main()
