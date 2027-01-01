"""Tables and charts from evaluation/results.jsonl:  python scripts/report_charts.py

Quality is measured in two ways:
- expected facts (evaluation/questions.json): keywords looked for by code;
- a review of each answer against its evidence (evaluation/review.json), with a grade and the error found.
  grade 2: every part answered, sometimes with a minor error; 1: partly; 0: not answered or mainly wrong.
  error: a claim that is false or that its passages do not support, even in a correct answer.

Response times are only comparable when all the answers come from one run, with nothing else using the computer.

Writes evaluation/summary.md, equal_sources.png, by_question_type.png, cost.png and architectures.png.
"""

import json
import re
import sys
from pathlib import Path
from statistics import mean, median

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402

FOLDER = Path(__file__).resolve().parent.parent / "evaluation"
NAMES = {"classic": "Classic RAG", "agent_docs": "Agent, documents only", "agent_full": "Agent, all sources",
         "multi": "Multi-agent, all sources", "multi_med": "Multi-agent + medicines agent"}
COLORS = {"classic": "#257de0", "agent_docs": "#f47230", "agent_full": "#00b894", "multi": "#7b4fc9",
          "multi_med": "#c2407a"}
INK, MUTED, GRID = "#191919", "#666666", "#e6e6e6"
GROUPS = ["documents", "complex documents", "SQL", "web", "2-3 sources"]

plt.rcParams.update({"font.family": "sans-serif", "font.sans-serif": ["Segoe UI", "Arial", "DejaVu Sans"],
                     "font.size": 10, "text.color": INK, "axes.labelcolor": MUTED,
                     "xtick.color": INK, "ytick.color": MUTED, "axes.edgecolor": GRID})

TIME = "Time per question"

# column title, value of one row, how to print it
MEASURES = [
    ("Expected facts found", lambda r: 100 * r["facts"], "{:.0f}%"),
    ("Complete answers (review)", lambda r: 100 * (r["review"]["grade"] == 2), "{:.0f}%"),
    ("Complete answers without any error (review)",
     lambda r: 100 * (r["review"]["grade"] == 2 and not r["review"]["error"]), "{:.0f}%"),
    ("Answers with a false or unsupported claim (review)", lambda r: 100 * bool(r["review"]["error"]), "{:.0f}%"),
    ("Answers with citations", lambda r: 100 * r["cited"], "{:.0f}%"),
    ("Right sources used", lambda r: 100 * r["right_sources"], "{:.0f}%"),
    (TIME, lambda r: r["metrics"]["latency_s"], "{:.0f} s"),
    ("Input tokens", lambda r: r["metrics"]["input_tokens"], "{:.0f}"),
    ("Output tokens", lambda r: r["metrics"]["output_tokens"], "{:.0f}"),
    ("Model calls", lambda r: r["metrics"]["llm_calls"], "{:.1f}"),
]


def body(answer: str) -> str:
    """The answer without the notices added by code (the saved answers of the comparison start them with a symbol)."""
    return re.split(r"\n\n(?:\u26A0|\u2139|Notice: |À noter : |تنبيه: )", answer)[0]


def fact_score(answer: str, facts: list) -> float:
    text = re.sub(r"\[\d+\]", "", body(answer))      # a citation number is not a fact
    return sum(bool(re.search(fact, text, re.IGNORECASE)) for fact in facts) / len(facts)


def table(rows: list, systems: list) -> list:
    lines = ["| Mean per question | " + " | ".join(NAMES[s] for s in systems) + " |", "|---|" + "---|" * len(systems)]
    for title, value, style in MEASURES:
        for label, average in [(title, mean)] + ([(f"{title}, median", median)] if title == TIME else []):
            cells = [style.format(average(value(r) for r in rows if r["system"] == s)) for s in systems]
            lines.append(f"| {label} | " + " | ".join(cells) + " |")
    return lines


def bars(axis, groups: list, series: dict, style: str, top: float = None) -> None:
    """series: system -> one value per group."""
    width = 0.8 / len(series)
    for i, (system, values) in enumerate(series.items()):
        x = [g + (i - (len(series) - 1) / 2) * width for g in range(len(groups))]
        drawn = axis.bar(x, values, width * 0.92, color=COLORS[system], label=NAMES[system], zorder=2)
        axis.bar_label(drawn, [style.format(v) for v in values], padding=3, fontsize=9, color=INK)
    axis.set_xticks(range(len(groups)), groups)
    axis.set_ylim(0, top or 1.18 * max(max(v) for v in series.values()))
    axis.grid(axis="y", color=GRID, linewidth=0.8, zorder=0)
    axis.spines[["top", "right", "left"]].set_visible(False)
    axis.tick_params(length=0)


def panels(rows, systems, chosen, title, path):
    figure, axes = plt.subplots(1, len(chosen), figsize=(3.1 * len(chosen), 3.9))
    for axis, wanted in zip(axes, chosen):
        name, value, style = next(m for m in MEASURES if m[0] == wanted)
        bars(axis, [""], {s: [mean(value(r) for r in rows if r["system"] == s)] for s in systems}, style)
        axis.set_title(name, fontsize=10, color=INK)
    finish(figure, axes[0], title, path)


def finish(figure, axis, title, path):
    handles, labels = axis.get_legend_handles_labels()
    figure.suptitle(title, x=0.01, ha="left", fontsize=13, fontweight="bold")
    figure.legend(handles, labels, loc="lower center", ncols=len(labels), frameon=False)
    figure.tight_layout(rect=(0, 0.07, 1, 0.97))
    figure.savefig(FOLDER / path, dpi=160, facecolor="white")
    plt.close(figure)


def main() -> None:
    rows = [json.loads(line) for line in (FOLDER / "results.jsonl").read_text(encoding="utf-8").splitlines()]
    facts = {q["id"]: q["facts"] for q in json.loads((FOLDER / "questions.json").read_text(encoding="utf-8"))}
    reviews = json.loads((FOLDER / "review.json").read_text(encoding="utf-8"))
    for r in rows:
        r["facts"] = fact_score(r["answer"], facts[r["id"]])
        r["review"] = reviews.get(f"{r['id']}/{r['system']}")
    failed = [r for r in rows if r["status"] == "error"]
    rows = [r for r in rows if r["status"] != "error"]
    if missing := [f"{r['id']}/{r['system']}" for r in rows if not r["review"]]:
        sys.exit("Not reviewed yet in evaluation/review.json: " + ", ".join(missing))
    medicines = [r for r in rows if r["group"] == "medicines"]      # asked only to the multi-agent
    rows = [r for r in rows if r["group"] != "medicines"]
    documents = [r for r in rows if "documents" in r["group"]]
    count, doc_count = len({r["id"] for r in rows}), len({r["id"] for r in documents})
    two, three = ["classic", "agent_full"], ["classic", "agent_full", "multi"]

    lines = ["# Classic RAG vs Agentic RAG", "", f"Model: {rows[0]['model']}. {count} questions, one run each. "
             f"Technical errors: {len(failed)}.", "",
             "The review (grades and errors) was done by an AI assistant that read each answer against its passages. "
             "Check it before relying on it.", "",
             f"## 1. Equal sources: documents only ({doc_count} questions)", "", *table(documents, list(NAMES)[:2]), "",
             f"## 2. Added value of SQL and web (all {count} questions)", "", *table(rows, two), "",
             f"## 3. One agent or several (all {count} questions, same three sources)", "",
             *table(rows, ["agent_full", "multi"]), "",
             f"## 4. Added value of the medicines agent ({len({r['id'] for r in medicines})} questions about medicines)", "",
             *table(medicines, ["multi", "multi_med"]), "",
             "## 5. Expected facts found, by type of question", "",
             "| Type | Questions | " + " | ".join(NAMES[s] for s in three) + " |", "|---|---|---|---|---|"]
    by_group = {s: [] for s in three}
    for group in GROUPS:
        for s in three:
            by_group[s].append(100 * mean(r["facts"] for r in rows if r["group"] == group and r["system"] == s))
        n = sum(r["group"] == group and r["system"] == "classic" for r in rows)
        lines.append(f"| {group} | {n} | " + " | ".join(f"{by_group[s][-1]:.0f}%" for s in three) + " |")
    lines += ["", "## 6. Every answer", "",
              "| Question | System | Sources | Facts | Grade | Error found | Time | Calls |", "|---|---|---|---|---|---|---|---|"]
    for r in sorted(rows + medicines, key=lambda r: r["id"]):
        lines.append(f"| {r['question']} | {NAMES[r['system']]} | {', '.join(r['used']) or '-'} | "
                     f"{100 * r['facts']:.0f}% | {r['review']['grade']}/2 | {r['review']['error'] or r['review'].get('note') or '-'} | "
                     f"{r['metrics']['latency_s']:.0f} s | {r['metrics']['llm_calls']} |")
    (FOLDER / "summary.md").write_text("\n".join(lines) + "\n", encoding="utf-8")

    panels(documents, list(NAMES)[:2], ["Expected facts found", "Complete answers (review)", TIME, "Model calls"],
           f"Equal sources: documents only ({doc_count} questions)", "equal_sources.png")
    panels(rows, two, [TIME, "Input tokens", "Output tokens", "Model calls"],
           f"Cost per question, all {count} questions", "cost.png")
    panels(rows, ["agent_full", "multi"], ["Expected facts found", "Complete answers (review)", TIME, "Input tokens"],
           f"One agent or several, all {count} questions", "architectures.png")
    figure, axis = plt.subplots(figsize=(10, 4.2))
    bars(axis, GROUPS, by_group, "{:.0f}%", top=112)
    axis.set_yticks(range(0, 101, 25), [f"{v}%" for v in range(0, 101, 25)])
    finish(figure, axis, "Expected facts found, by type of question", "by_question_type.png")
    print("\n".join(lines[:70]))


if __name__ == "__main__":
    sys.stdout.reconfigure(encoding="utf-8", errors="replace")
    main()
