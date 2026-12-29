"""Build the document index in one command: MedQuAD -> chunks.json (BM25) + ChromaDB (dense).

    python scripts/build_index.py              # first 5000 documents (about 9,900 chunks)
    python scripts/build_index.py --all        # the whole dataset
    python scripts/build_index.py --no-dense   # BM25 only, no model download for embeddings
"""

import argparse
import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.append(str(ROOT / "src"))


def build(limit=5000, dense=True, data_dir=ROOT / "data", chroma_dir=ROOT / "chroma_db") -> int:
    from ingestion import MedQuADLoader
    from preprocessing import TextPreprocessor

    loader = MedQuADLoader(data_dir=str(data_dir))
    documents = loader.process_documents(loader.load_from_huggingface())
    if limit:
        documents = documents[:limit]

    preprocessor = TextPreprocessor()
    documents = preprocessor.process_documents(documents)
    documents = preprocessor.remove_duplicates(documents)
    documents = preprocessor.filter_by_length(documents, min_length=50, max_length=5000)
    chunks = preprocessor.create_chunks(documents, chunk_size=800, chunk_overlap=100)

    chunks_path = Path(data_dir) / "processed" / "chunks.json"
    chunks_path.write_text(json.dumps(chunks, ensure_ascii=False), encoding="utf-8")
    print(f"Wrote {len(chunks)} chunks to {chunks_path}")

    if dense:
        from embeddings import MultilingualEmbedder
        from vector_store import ChromaVectorStore

        # Only the chunk text is embedded (the old fast script embedded the whole dictionary).
        vectors = MultilingualEmbedder().encode_documents([c["content"] for c in chunks], batch_size=32)
        store = ChromaVectorStore(persist_directory=str(chroma_dir))
        store.create_collection(reset=True)
        store.add_documents([{**chunk, "embedding": vector} for chunk, vector in zip(chunks, vectors)])
    return len(chunks)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--limit", type=int, default=5000)
    parser.add_argument("--all", action="store_true")
    parser.add_argument("--no-dense", action="store_true")
    args = parser.parse_args()
    build(limit=None if args.all else args.limit, dense=not args.no_dense)
