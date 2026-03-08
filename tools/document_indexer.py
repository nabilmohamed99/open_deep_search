"""
Document indexer — builds a FAISS vector store from local documents.
Supports PDF, DOCX, TXT, Markdown, PPTX, and CSV files.

Usage:
    python -m tools.document_indexer --docs-dir ./documents
"""

from __future__ import annotations

import os
import sys
import argparse
from pathlib import Path

from langchain_text_splitters import RecursiveCharacterTextSplitter
from langchain_community.vectorstores import FAISS
from langchain_huggingface import HuggingFaceEmbeddings
from langchain_core.documents import Document

from config import DOCS_DIR, VECTORSTORE_DIR, CHUNK_SIZE, CHUNK_OVERLAP, EMBEDDING_MODEL


# ─── Document Loaders ────────────────────────────────────────────────────────

def load_pdf(path: str) -> list[Document]:
    """Load a PDF file and return documents with metadata."""
    from pypdf import PdfReader
    reader = PdfReader(path)
    docs = []
    for i, page in enumerate(reader.pages):
        text = page.extract_text() or ""
        if text.strip():
            docs.append(Document(
                page_content=text,
                metadata={
                    "source": os.path.basename(path),
                    "page": i + 1,
                    "type": "pdf",
                    "full_path": path,
                },
            ))
    return docs


def load_docx(path: str) -> list[Document]:
    """Load a DOCX file."""
    from docx import Document as DocxDocument
    doc = DocxDocument(path)
    text = "\n".join(p.text for p in doc.paragraphs if p.text.strip())
    if text.strip():
        return [Document(
            page_content=text,
            metadata={
                "source": os.path.basename(path),
                "type": "docx",
                "full_path": path,
            },
        )]
    return []


def load_text(path: str) -> list[Document]:
    """Load a TXT or MD file."""
    with open(path, "r", encoding="utf-8", errors="ignore") as f:
        text = f.read()
    if text.strip():
        ext = Path(path).suffix.lstrip(".")
        return [Document(
            page_content=text,
            metadata={
                "source": os.path.basename(path),
                "type": ext,
                "full_path": path,
            },
        )]
    return []


def load_csv(path: str) -> list[Document]:
    """Load a CSV file as documents (each row or chunk)."""
    import csv
    docs = []
    with open(path, "r", encoding="utf-8", errors="ignore") as f:
        reader = csv.reader(f)
        headers = next(reader, None)
        if headers:
            for i, row in enumerate(reader):
                text = " | ".join(f"{h}: {v}" for h, v in zip(headers, row) if v.strip())
                if text.strip():
                    docs.append(Document(
                        page_content=text,
                        metadata={
                            "source": os.path.basename(path),
                            "row": i + 2,
                            "type": "csv",
                            "full_path": path,
                        },
                    ))
    return docs


def load_pptx(path: str) -> list[Document]:
    """Load a PPTX file."""
    try:
        from pptx import Presentation
        prs = Presentation(path)
        docs = []
        for i, slide in enumerate(prs.slides, 1):
            texts = []
            for shape in slide.shapes:
                if hasattr(shape, "text") and shape.text.strip():
                    texts.append(shape.text.strip())
            if texts:
                docs.append(Document(
                    page_content="\n".join(texts),
                    metadata={
                        "source": os.path.basename(path),
                        "slide": i,
                        "type": "pptx",
                        "full_path": path,
                    },
                ))
        return docs
    except ImportError:
        print(f"  ⚠️ python-pptx not installed, skipping {path}")
        return []


LOADERS = {
    ".pdf": load_pdf,
    ".docx": load_docx,
    ".doc": load_docx,
    ".txt": load_text,
    ".md": load_text,
    ".csv": load_csv,
    ".pptx": load_pptx,
}


def load_all_documents(docs_dir: str) -> list[Document]:
    """Load all supported documents from a directory (recursive)."""
    docs = []
    docs_path = Path(docs_dir)

    if not docs_path.exists():
        print(f"⚠️  Documents directory not found: {docs_dir}")
        print(f"   Create it and add your PDF/DOCX/TXT/CSV/PPTX files.")
        return docs

    supported = ", ".join(LOADERS.keys())
    print(f"   Supported formats: {supported}")

    for file_path in sorted(docs_path.rglob("*")):
        suffix = file_path.suffix.lower()
        if suffix in LOADERS:
            try:
                loaded = LOADERS[suffix](str(file_path))
                docs.extend(loaded)
                print(f"  ✅ Loaded: {file_path.name} ({len(loaded)} sections)")
            except Exception as e:
                print(f"  ❌ Error loading {file_path.name}: {e}")

    return docs


# ─── Vectorstore Builder ─────────────────────────────────────────────────────

def build_vectorstore(
    docs_dir: str = DOCS_DIR,
    vectorstore_dir: str = VECTORSTORE_DIR,
    chunk_size: int = CHUNK_SIZE,
    chunk_overlap: int = CHUNK_OVERLAP,
) -> FAISS | None:
    """
    Build or rebuild the FAISS vector store from documents.

    Returns the FAISS vectorstore object, or None if no documents found.
    """
    print(f"\n📚 Loading documents from: {docs_dir}")
    documents = load_all_documents(docs_dir)

    if not documents:
        print("⚠️  No documents found. Skipping vectorstore build.")
        return None

    print(f"\n✂️  Splitting {len(documents)} document sections (chunk_size={chunk_size})...")
    splitter = RecursiveCharacterTextSplitter(
        chunk_size=chunk_size,
        chunk_overlap=chunk_overlap,
        separators=["\n\n", "\n", ". ", ", ", " ", ""],
    )
    chunks = splitter.split_documents(documents)
    print(f"   → {len(chunks)} chunks created")

    print(f"\n🧮 Building embeddings with: {EMBEDDING_MODEL}")
    embeddings = HuggingFaceEmbeddings(
        model_name=EMBEDDING_MODEL,
        model_kwargs={"device": "cpu"},
    )

    print("📦 Building FAISS index...")
    vectorstore = FAISS.from_documents(chunks, embeddings)

    # Save to disk
    os.makedirs(vectorstore_dir, exist_ok=True)
    vectorstore.save_local(vectorstore_dir)
    print(f"✅ Vectorstore saved to: {vectorstore_dir} ({len(chunks)} chunks indexed)")

    return vectorstore


def load_vectorstore(vectorstore_dir: str = VECTORSTORE_DIR) -> FAISS | None:
    """Load an existing FAISS vectorstore from disk."""
    index_path = os.path.join(vectorstore_dir, "index.faiss")
    if not os.path.exists(index_path):
        return None

    embeddings = HuggingFaceEmbeddings(
        model_name=EMBEDDING_MODEL,
        model_kwargs={"device": "cpu"},
    )
    return FAISS.load_local(
        vectorstore_dir, embeddings, allow_dangerous_deserialization=True
    )


# ─── CLI ─────────────────────────────────────────────────────────────────────
if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Index documents into FAISS vectorstore")
    parser.add_argument("--docs-dir", default=DOCS_DIR, help="Documents directory")
    parser.add_argument("--output-dir", default=VECTORSTORE_DIR, help="Vectorstore output directory")
    args = parser.parse_args()

    build_vectorstore(docs_dir=args.docs_dir, vectorstore_dir=args.output_dir)
