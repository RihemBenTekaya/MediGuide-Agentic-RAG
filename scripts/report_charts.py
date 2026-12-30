"""Tables and charts from evaluation/results.jsonl:  python scripts/report_charts.py

Writes evaluation/summary.md, evaluation/equal_sources.png, evaluation/by_question_type.png, evaluation/cost.png.
"""

import json
import sys
from pathlib import Path
from statistics import mean

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402

FOLDER = Path(__file__).resolve().parent.parent / "evaluation"
NAMES = {"classic": "Classic RAG", "agent_docs": "Agent, documents only", "agent_full": "Agent, all sources"}
COLORS = {"classic": "#257de0", "agent_docs": "#f47230", "agent_full": "#00b894"}
INK, MUTED, GRID = "#191919", "#666666", "#e6e6e6"
GROUPS = ["documents", "complex documents", "SQL", "web", "2-3 sources"]

plt.rcParams.update({"font.family": "sans-serif", "font.sans-serif": ["Segoe UI", "Arial", "DejaVu Sans"],
                     "font.size": 10, "text.color": INK, "axes.labelcolor": MUTED,
                     "xtick.color": INK, "ytick.color": MUTED, "axes.edgecolor": GRID})

# column title, value of one row, how to print it
MEASURES = [
    ("Expected facts found", lambda r: 100 * r["facts"], "{:.0f}%"),
    ("Relevance (judge, 1-5)", lambda r: r["judge"]["relevance"], "{:.1f}"),
    ("Answers with a claim flagged as unsupported (judge)",
     lambda r: 100 * bool(r["judge"]["unsupported_claim"].strip()), "{:.0f}%"),
    ("Answers with citations", lambda r: 100 * r["cited"], "{:.0f}%"),
    ("Right sources used", lambda r: 100 * r["right_sources"], "{:.0f}%"),
    ("Time per question", lambda r: r["metrics"]["latency_s"], "{:.0f} s"),
    ("Input tokens", lambda r: r["metrics"]["input_tokens"], "{:.0f}"),
    ("Output tokens", lambda r: r["metrics"]["output_tokens"], "{:.0f}"),
    ("Model calls", lambda r: r["metrics"]["llm_calls"], "{:.1f}"),
]


def table(rows: list, systems: list) -> list:
    lines = ["| Mean per question | " + " | ".join(NAMES[s] for s in systems) + " |", "|---|" + "---|" * len(systems)]
    for title, value, style in MEASURES:
        cells = [style.format(mean(value(r) for r in rows if r["system"] == s)) for s in systems]
        lines.append(f"| {title} | " + " | ".join(cells) + " |")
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
    failed = [r for r in rows if r["status"] == "error"]
    rows = [r for r in rows if r["status"] != "error"]
    if any("judge" not in r for r in rows):
        sys.exit("Some answers are not judged yet: run scripts/compare.py again.")
    documents = [r for r in rows if "documents" in r["group"]]
    count, doc_count = len({r["id"] for r in rows}), len({r["id"] for r in documents})
    two = ["classic", "agent_full"]

    lines = ["# Classic RAG vs Agentic RAG", "", f"Model: {rows[0]['model']}. {count} questions, one run each. "
             f"Technical errors: {len(failed)}.", "",
             f"## 1. Equal sources: documents only ({doc_count} questions)", "", *table(documents, list(NAMES)[:2]), "",
             f"## 2. Added value of SQL and web (all {count} questions)", "", *table(rows, two), "",
             "## 3. Expected facts found, by type of question", "",
             "| Type | Questions | Classic RAG | Agent, all sources |", "|---|---|---|---|"]
    by_group = {s: [] for s in two}
    for group in GROUPS:
        for s in two:
            by_group[s].append(100 * mean(r["facts"] for r in rows if r["group"] == group and r["system"] == s))
        n = sum(r["group"] == group and r["system"] == "classic" for r in rows)
        lines.append(f"| {group} | {n} | {by_group['classic'][-1]:.0f}% | {by_group['agent_full'][-1]:.0f}% |")
    lines += ["", "## 4. Every answer", "", "| Question | System | Status | Sources | Facts | Relevance | Time | Calls |",
              "|---|---|---|---|---|---|---|---|"]
    for r in sorted(rows, key=lambda r: r["id"]):
        lines.append(f"| {r['question']} | {NAMES[r['system']]} | {r['status']} | {', '.join(r['used']) or '-'} | "
                     f"{100 * r['facts']:.0f}% | {r['judge']['relevance']} | {r['metrics']['latency_s']:.0f} s | "
                     f"{r['metrics']['llm_calls']} |")
    (FOLDER / "summary.md").write_text("\n".join(lines) + "\n", encoding="utf-8")

    panels(documents, list(NAMES)[:2], ["Expected facts found", "Relevance (judge, 1-5)", "Time per question", "Model calls"],
           f"Equal sources: documents only ({doc_count} questions)", "equal_sources.png")
    panels(rows, two, ["Time per question", "Input tokens", "Output tokens", "Model calls"],
           f"Cost per question, all {count} questions", "cost.png")
    figure, axis = plt.subplots(figsize=(9, 4.2))
    bars(axis, GROUPS, by_group, "{:.0f}%", top=112)
    axis.set_yticks(range(0, 101, 25), [f"{v}%" for v in range(0, 101, 25)])
    finish(figure, axis, "Expected facts found, by type of question", "by_question_type.png")
    print("\n".join(lines[:44]))


if __name__ == "__main__":
    sys.stdout.reconfigure(encoding="utf-8", errors="replace")
    main()
