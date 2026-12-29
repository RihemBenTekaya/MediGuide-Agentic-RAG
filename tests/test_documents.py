"""Document search and the index builder, with stand-ins for the two downloads."""

import json
import sys
import types

import numpy as np
import pytest

from agentic.tools.base import Source
from agentic.tools.documents import DocumentSearch
from conftest import ROOT


def test_keyword_search_returns_the_shared_fields(chunks, tmp_path):
    search = DocumentSearch(str(chunks), str(tmp_path / "no_vectors"))
    results = search.search("What are the symptoms of Epidermolysis bullosa simplex, localized ?", top_k=3)
    assert search.method == "sparse" and "BM25 only" in search.warning
    assert results and set(Source.__annotations__) <= set(results[0])
    assert any("Epidermolysis bullosa" in r["title"] for r in results)


def test_missing_index_says_what_to_run(tmp_path):
    with pytest.raises(FileNotFoundError, match="build_index"):
        DocumentSearch(str(tmp_path / "absent.json"), str(tmp_path)).search("anemia")


def fake_vectors(texts):
    """Bag-of-words hashing: similar texts get similar vectors."""
    out = np.zeros((len(texts), 64), dtype="float32")
    for row, text in enumerate(texts):
        for word in text.lower().split():
            out[row, sum(map(ord, word)) % 64] += 1.0
    return out / np.linalg.norm(out, axis=1, keepdims=True).clip(min=1e-9)


class FakeEmbedder:
    seen: list = []

    def __init__(self, *args, **kwargs):
        pass

    def encode_documents(self, texts, **kwargs):
        FakeEmbedder.seen = list(texts)
        return fake_vectors(texts)

    def encode_queries(self, texts, **kwargs):
        return fake_vectors(texts)


def test_build_index_then_hybrid_search(tmp_path, monkeypatch):
    pytest.importorskip("chromadb")
    pandas = pytest.importorskip("pandas")
    rows = json.loads((ROOT / "data" / "processed" / "evaluation_set.json").read_text(encoding="utf-8"))
    monkeypatch.setitem(sys.modules, "datasets",
                        types.SimpleNamespace(load_dataset=lambda *a, **k: pandas.DataFrame(rows)))
    monkeypatch.setitem(sys.modules, "embeddings", types.SimpleNamespace(MultilingualEmbedder=FakeEmbedder))
    for module in ("ingestion", "preprocessing", "retriever", "vector_store"):
        monkeypatch.delitem(sys.modules, module, raising=False)

    from scripts.build_index import build

    (tmp_path / "processed").mkdir(parents=True)
    count = build(limit=None, data_dir=tmp_path, chroma_dir=tmp_path / "chroma")
    assert count > 100
    assert all(isinstance(t, str) and not t.startswith("{") for t in FakeEmbedder.seen)

    search = DocumentSearch(str(tmp_path / "processed" / "chunks.json"), str(tmp_path / "chroma"))
    results = search.search("What are the symptoms of Epidermolysis bullosa simplex, localized ?", top_k=3)
    assert search.method == "hybrid" and len(results) == 3
