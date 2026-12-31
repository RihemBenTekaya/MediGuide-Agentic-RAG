# MediGuide: Agentic RAG

A health information assistant in English, French and Arabic. It chooses between several sources, combines them,
checks its own answer and cites where each statement comes from. Built with LangChain and LangGraph, in two
architectures: one agent with tools, or an orchestrator with specialist agents.

> Educational project. It does not replace a health professional, and the doctors in the directory are fictional.

## Install and run

You need Python 3.10+ and [Ollama](https://ollama.com).

```bash
pip install -r requirements.txt
ollama pull llama3.1:8b
python scripts/build_index.py              # downloads MedQuAD and the embedding model, once
python -m streamlit run app/streamlit_app.py    # web interface: http://localhost:8501
```

The sidebar switches between the single agent, the multi-agent and the classic RAG.
`python scripts/ask.py` gives the same chat in the terminal. The SQL database is included; `python db/seed.py` rebuilds it.

## How it works

### One agent (default)

```mermaid
flowchart TD
    Q[Question] --> G{Guardrails}
    G -- emergency, injection, off topic --> F[Fixed reply]
    G -- ok --> A[Agent chooses]
    A -- search --> T[Documents / SQL / Web]
    T --> A
    A -- answer --> R{Review}
    R -- missing citation, unsupported or unsafe --> V[Rewrite]
    V --> R
    R -- incomplete --> A
    R -- good --> E[Answer, sources, notices]
```

### Multi-agent

```mermaid
flowchart TD
    Q[Question] --> G{Guardrails}
    G -- stopped --> F[Fixed reply]
    G -- ok --> O[Orchestrator splits the question]
    O --> D[Documents agent]
    O --> S[SQL agent]
    O --> W[Web agent]
    O --> M[Medicines agent]
    D & S & W & M --> C[Results merged]
    C -- nothing found --> O
    C --> N[Writer] --> R{Review}
    R -- problem --> V[Rewrite] --> R
    R -- incomplete --> O
    R -- good --> E[Answer, sources, notices]
```

Each specialist sees only its task, and reformulates once when it finds nothing.

### Sources

| Source | Code | What it does |
|---|---|---|
| Documents | `agentic/tools/documents.py` | Hybrid search (E5 + BM25) in MedQuAD, the retriever of the first project |
| SQL | `agentic/tools/sql.py`, `db/` | The model writes a SELECT on 3 linked tables; the connection is read-only |
| Web | `agentic/tools/web.py` | Free search engines (ddgs), for recent information |
| Medicines (extra agent, multi-agent only) | `agentic/tools/medicines.py` | Official US leaflets from openFDA: uses, side effects, interactions, warnings. The dosage section is never read |

The graphs are in `agentic/graphs/single.py` and `multi.py`, the safety rules in `agentic/guardrails.py`, the prompts
in `agentic/prompts.py`. Every step, search and source is recorded in a trace, visible under each answer.

### MCP server

`mcp_server.py` exposes the four tools to any MCP client. For Claude Desktop, VS Code or another client:

```json
{"mcpServers": {"mediguide": {"command": "python", "args": ["C:/path/to/MediGuide-Agentic-RAG/mcp_server.py"]}}}
```

## Settings

Defaults are in `agentic/config.py`. To change one, create a `.env` file (never commit it):

```bash
# Hosted model instead of Ollama, much faster on a small GPU
LLM_PROVIDER=groq
GROQ_API_KEY=your_key
# Architecture of scripts/ask.py: single or multi
ARCHITECTURE=multi
# Others: LLM_MODEL, REFLECTION=false, SCOPE_CHECK=false, TOP_K, MAX_AGENT_STEPS, MAX_LLM_CALLS
```

## Tests and comparison

```bash
python -m pytest                     # code tests, no model needed
python scripts/functional_tests.py   # functional tests with the real model (add --multi for the multi-agent)
python scripts/compare.py            # all systems on the same questions -> evaluation/results.jsonl; close other programs first
python scripts/report_charts.py      # tables and charts -> evaluation/summary.md (needs the grades in evaluation/review.json)
```

Results: [comparison](evaluation/summary.md), functional tests of the [single agent](evaluation/functional_tests.md) and of
the [multi-agent](evaluation/functional_tests_multi.md). Report (in French): [rapport/](rapport/).

---

# First project: the classic RAG

The rest of this page describes the first version. Its retriever (`src/`) is reused by the agent, and
`agentic/classic.py` runs its method for the comparison. Its web interface was replaced by the one above, and
the index is now built with `scripts/build_index.py`.

**MediGuide** is an intelligent, multilingual medical information assistant powered by Retrieval-Augmented Generation (RAG). It provides patient-friendly medical information in English and French, using the MedQuAD dataset and cross-lingual semantic search.

[![Python 3.8+](https://img.shields.io/badge/python-3.8+-blue.svg)](https://www.python.org/downloads/)
[![License: MIT](https://img.shields.io/badge/License-MIT-yellow.svg)](https://opensource.org/licenses/MIT)

---

##  Project Overview

**Purpose:** Educational AI assistant for general medical information aimed at patients and the general public.

**Key Features:**
-  **Multilingual Support:** Ask questions in English or French
-  **Advanced Retrieval:** Hybrid search combining dense embeddings and BM25
-  **Medical Safety:** Built-in guardrails and emergency detection
-  **Grounded Answers:** Responses based on verified medical documents
-  **Cross-Lingual Search:** French queries retrieve English documents seamlessly
-  **Interactive UI:** Clean Streamlit interface with conversation history

** Important Disclaimer:** MediGuide provides general information for educational purposes only. It does **not** replace professional medical advice, diagnosis, or treatment.

---

##  Architecture

### RAG Pipeline

```
┌─────────────────┐
│  User Question  │ (English/French)
└────────┬────────┘
         │
         ▼
┌─────────────────────────────┐
│  Multilingual Embeddings    │ (E5-small)
│  "query: <question>"        │
└────────┬────────────────────┘
         │
         ▼
┌─────────────────────────────┐
│   Hybrid Retrieval          │
│  - Dense (ChromaDB)         │
│  - Sparse (BM25)            │
└────────┬────────────────────┘
         │
         ▼
┌─────────────────────────────┐
│  Top-K Documents            │ (with metadata)
└────────┬────────────────────┘
         │
         ▼
┌─────────────────────────────┐
│  Context Augmentation       │
│  + Safety Guardrails        │
└────────┬────────────────────┘
         │
         ▼
┌─────────────────────────────┐
│  LLM Generation             │ (Llama 3.1 8B, Ollama)
└────────┬────────────────────┘
         │
         ▼
┌─────────────────────────────┐
│  Patient-Friendly Answer    │ + Sources + Disclaimer
└─────────────────────────────┘
```

### Technology Stack

| Component | Technology |
|-----------|-----------|
| **Language** | Python 3.8+ |
| **Dataset** | MedQuAD (Medical QA Dataset) |
| **Embeddings** | intfloat/multilingual-e5-small |
| **Vector Store** | ChromaDB |
| **Sparse Retrieval** | BM25Okapi |
| **LLM** | Llama 3.1 8B (Ollama) |
| **Frontend** | Streamlit |
| **Evaluation** | Custom metrics + scikit-learn |

---

##  Project Structure

```
MedQuAD/
├── data/
│   ├── raw/                    # Raw MedQuAD data
│   └── processed/              # Processed documents and chunks
├── src/
│   ├── ingestion.py           # Dataset loading and processing
│   ├── preprocessing.py       # Text cleaning and chunking
│   ├── embeddings.py          # Multilingual embeddings (E5)
│   ├── vector_store.py        # ChromaDB management
│   ├── retriever.py           # Dense, sparse, hybrid retrieval
│   ├── generator.py           # LLM answer generation (Ollama)
│   └── evaluation.py          # Retrieval and answer metrics
├── app/
│   └── streamlit_app.py       # Interactive web interface
├── notebooks/
│   └── exploration.ipynb      # Dataset exploration notebook
├── results/                    # Evaluation results and exports
├── chroma_db/                  # Persistent vector database
├── requirements.txt            # Python dependencies
└── README.md                  # This file
```

---

##  Testing Individual Modules

Each module can be tested independently:

```bash
# Test data ingestion
python src/ingestion.py

# Test preprocessing
python src/preprocessing.py

# Test embeddings
python src/embeddings.py

# Test vector store
python src/vector_store.py

# Test retrieval
python src/retriever.py

# Test answer generation (requires Ollama)
python src/generator.py

# Test evaluation metrics
python src/evaluation.py
```

---

##  Evaluation

### Running Evaluations

```python
from src.evaluation import RAGEvaluator
from src.embeddings import MultilingualEmbedder
from src.retriever import MedicalRetriever
from src.generator import MedicalAnswerGenerator

# Initialize evaluator
evaluator = RAGEvaluator()

# Test retrieval metrics
metrics = evaluator.evaluate_retrieval(
    retrieved_docs=retrieved_docs,
    relevant_ids=['doc1', 'doc2'],
    k_values=[1, 3, 5, 10]
)

# Test cross-lingual retrieval
cross_lingual = evaluator.evaluate_cross_lingual_retrieval(
    queries_en=['What is anemia?'],
    queries_fr=['Qu\'est-ce que l\'anémie ?'],
    retriever=retriever,
    top_k=5
)
```

### Metrics Implemented

**Retrieval Metrics:**
- Recall@K
- Precision@K
- MRR (Mean Reciprocal Rank)
- NDCG@K (Normalized Discounted Cumulative Gain)

**Answer Quality Metrics:**
- Answer Similarity (using embeddings)
- Faithfulness (context overlap)
- Coverage
- Cross-lingual retrieval overlap

---

##  Configuration

### Chunk Parameters

Modify in `src/preprocessing.py`:
```python
chunk_size = 500        # Characters per chunk
chunk_overlap = 50      # Overlapping characters
```

### Embedding Model

Change model in `src/embeddings.py`:
```python
model_name = "intfloat/multilingual-e5-small"
# Alternatives:
# - "BAAI/bge-m3" (larger, better performance)
# - "sentence-transformers/paraphrase-multilingual-MiniLM-L12-v2"
```

### LLM Configuration

Modify in `src/generator.py`:
```python
model_name = "llama3.1:8b"
temperature = 0.3       # Lower = more deterministic
max_tokens = 1024       # Maximum response length
```

---

##  Troubleshooting

### Issue: index or collection not found
**Solution:** Build the index:
```bash
python scripts/build_index.py
```

### Issue: "Out of memory during embedding"
**Solution:** Reduce batch size in `src/embeddings.py`:
```python
batch_size = 16  # Reduce from 32
```

### Issue: Slow embeddings generation
**Solution:** Use GPU if available, or reduce dataset size for testing

---

## 📚 Dataset Information

### MedQuAD Dataset

**Source:** [keivalya/MedQuad-MedicalQnADataset](https://huggingface.co/datasets/keivalya/MedQuad-MedicalQnADataset)

**Original Source:** [MedQuAD GitHub](https://github.com/abachaa/MedQuAD)

**Content:**
- Medical question-answer pairs
- Sourced from NIH and trusted medical institutions
- Covers 37+ question types
- Topics: symptoms, treatments, prevention, diagnosis, etc.

**Citation:**
```
@inproceedings{medquad,
  title={A Question-Entailment Approach to Question Answering},
  author={Ben Abacha, Asma and Demner-Fushman, Dina},
  booktitle={BMC bioinformatics},
  year={2019}
}
```

---

##  Safety Features

MediGuide implements several safety guardrails:

1. **Emergency Detection:** Identifies urgent medical situations and directs users to emergency services
2. **No Diagnosis:** Never provides personal medical diagnoses
3. **No Prescriptions:** Never prescribes medications or treatments
4. **Source Grounding:** Answers only based on retrieved context
5. **Explicit Disclaimers:** Every response includes safety disclaimers
6. **Refusal Capability:** Clearly states when information is unavailable

---

##  Contributing

Contributions are welcome! Please:

1. Fork the repository
2. Create a feature branch (`git checkout -b feature/amazing-feature`)
3. Commit your changes (`git commit -m 'Add amazing feature'`)
4. Push to the branch (`git push origin feature/amazing-feature`)
5. Open a Pull Request

---

## License

This project is for educational purposes. The MedQuAD dataset has its own license terms. Please refer to the [original MedQuAD repository](https://github.com/abachaa/MedQuAD) for dataset licensing.

---

##  Acknowledgments

- **MedQuAD Dataset:** Asma Ben Abacha and Dina Demner-Fushman
- **E5 Embeddings:** Microsoft Research
- **ChromaDB:** Chroma team
- **Ollama:** Local LLM inference
- **HuggingFace:** Model hosting and datasets

---

##  Contact

For questions or issues, open an issue in this repository.

---

##  Project Timeline

This project was developed as part of a mini-project assignment:

- **Course:** Prompt Engineering & Agentic AI
- **Academic Year:** 2026/2027
- **Institution:** 5th Year Computer Engineering
- **Instructor:** Dr. Ing. Rihab LAAJILI

---

##  Project Statistics

| Metric | Value |
|--------|-------|
| **Total Documents** | ~16,000+ from MedQuAD |
| **Chunk Size** | 500 characters |
| **Embedding Dimension** | 384 (E5-small) |
| **Languages Supported** | English, French |
| **Retrieval Methods** | 3 (Dense, Sparse, Hybrid) |
| **LLM Model** | Llama 3.1 8B |

