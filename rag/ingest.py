"""
rag/ingest.py
-------------
Ingest regulatory PDFs (Basel III, GDPR, EBA guidelines, etc.) into a
persistent ChromaDB collection.

Expected layout:

    data/regulatory_pdfs/
        basel_iii.pdf
        gdpr.pdf
        eba_guidelines.pdf
        ...

Run:
    python -m rag.ingest

Chunking:  RecursiveCharacterTextSplitter, ~500 tokens, overlap 50.
Embedding: sentence-transformers/all-MiniLM-L6-v2 (local, no API key).

The collection name is `regulatory_v2`; metadata per chunk:
    {source: filename, page: int, chunk_id: int}
"""
from __future__ import annotations

import sys
from pathlib import Path

# allow `python -m rag.ingest` and `python rag/ingest.py`
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from config_v2 import PATHS

COLLECTION = "regulatory_v2"
CHUNK_SIZE = 500
CHUNK_OVERLAP = 50
EMBED_MODEL = "sentence-transformers/all-MiniLM-L6-v2"


def load_pdfs(pdf_dir: Path):
    """Iterate over PDF pages using langchain_community.PyPDFLoader."""
    try:
        from langchain_community.document_loaders import PyPDFLoader
    except ImportError as e:
        raise RuntimeError(
            "langchain-community not installed. `pip install langchain langchain-community pypdf`"
        ) from e

    if not pdf_dir.exists():
        raise FileNotFoundError(
            f"{pdf_dir} not found. Create it and drop Basel/GDPR PDFs inside."
        )

    pdfs = sorted(pdf_dir.glob("*.pdf"))
    if not pdfs:
        raise FileNotFoundError(
            f"No PDFs found in {pdf_dir}. Download Basel III and GDPR PDFs first."
        )

    for pdf in pdfs:
        print(f"[ingest] loading {pdf.name}")
        loader = PyPDFLoader(str(pdf))
        for doc in loader.load():
            doc.metadata["source"] = pdf.name
            yield doc


def chunk(docs):
    from langchain_text_splitters import RecursiveCharacterTextSplitter
    splitter = RecursiveCharacterTextSplitter(
        chunk_size=CHUNK_SIZE,
        chunk_overlap=CHUNK_OVERLAP,
        separators=["\n\n", "\n", ". ", " ", ""],
    )
    chunks = splitter.split_documents(docs)
    for i, c in enumerate(chunks):
        c.metadata["chunk_id"] = i
    print(f"[ingest] produced {len(chunks)} chunks")
    return chunks


def index(chunks, persist_dir: Path):
    try:
        import chromadb
        from chromadb.utils import embedding_functions
    except ImportError as e:
        raise RuntimeError("chromadb not installed. `pip install chromadb sentence-transformers`") from e

    persist_dir.mkdir(parents=True, exist_ok=True)
    client = chromadb.PersistentClient(path=str(persist_dir))
    embedder = embedding_functions.SentenceTransformerEmbeddingFunction(model_name=EMBED_MODEL)

    # wipe + recreate so re-ingest is idempotent
    try:
        client.delete_collection(COLLECTION)
    except Exception:
        pass
    collection = client.create_collection(COLLECTION, embedding_function=embedder)

    # batched insert (ChromaDB has a per-call cap around 5k)
    BATCH = 256
    for start in range(0, len(chunks), BATCH):
        batch = chunks[start : start + BATCH]
        collection.add(
            ids=[f"chunk-{c.metadata['chunk_id']}" for c in batch],
            documents=[c.page_content for c in batch],
            metadatas=[
                {
                    "source": c.metadata.get("source", "unknown"),
                    "page": int(c.metadata.get("page", 0)),
                    "chunk_id": int(c.metadata["chunk_id"]),
                }
                for c in batch
            ],
        )
        print(f"[ingest] indexed {min(start + BATCH, len(chunks))}/{len(chunks)}")

    print(f"[ingest] collection '{COLLECTION}' persisted to {persist_dir}")
    return collection


def main():
    pdf_dir = Path(PATHS.regulatory_pdfs_dir)
    persist_dir = Path(PATHS.chroma_dir)
    docs = list(load_pdfs(pdf_dir))
    chunks = chunk(docs)
    index(chunks, persist_dir)
    print("[ingest] done.")


if __name__ == "__main__":
    main()
