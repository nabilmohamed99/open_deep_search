"""
Document retriever tool — semantic search in the FAISS vectorstore.
Used by document subagents to find relevant chunks from internal documents.
"""

from __future__ import annotations

from langchain_core.tools import tool
from tools.document_indexer import load_vectorstore


# Lazy-loaded vectorstore (loaded once on first use)
_vectorstore = None


def _get_vectorstore():
    """Get or initialize the vectorstore."""
    global _vectorstore
    if _vectorstore is None:
        _vectorstore = load_vectorstore()
    return _vectorstore


def reload_vectorstore():
    """Force reload of the vectorstore (e.g., after re-indexing)."""
    global _vectorstore
    _vectorstore = load_vectorstore()
    return _vectorstore is not None


@tool
def document_retriever(query: str, k: int = 6) -> str:
    """
    Search internal Orange Maroc documents using semantic similarity.
    Returns the most relevant document chunks matching the query.

    Use varied queries (synonyms, reformulations) to maximize recall.
    Results include source file, page number, and relevance score.

    Args:
        query: Search query describing what you're looking for in the documents.
        k: Number of document chunks to retrieve (default: 6, max: 15).
    """
    vs = _get_vectorstore()
    if vs is None:
        return (
            "⚠️ No document vectorstore available. "
            "Run `python -m tools.document_indexer` to index your documents first.\n"
            "Place documents in the ./documents/ folder (PDF, DOCX, TXT, CSV, PPTX supported)."
        )

    k = min(k, 15)  # safety cap

    try:
        results = vs.similarity_search_with_score(query, k=k)

        if not results:
            return "No relevant documents found for this query. Try different keywords or synonyms."

        output_parts = []
        for i, (doc, score) in enumerate(results, 1):
            source = doc.metadata.get("source", "Unknown")
            page = doc.metadata.get("page", doc.metadata.get("slide", doc.metadata.get("row", "N/A")))
            doc_type = doc.metadata.get("type", "unknown")
            relevance = max(0, min(1, 1 - score))  # normalize to 0-1

            content = doc.page_content[:800]
            output_parts.append(
                f"**[{i}] {source} (page/section: {page}, type: {doc_type}) — relevance: {relevance:.2f}**\n"
                f"{content}\n"
            )

        header = f"Found {len(results)} relevant document chunks for: \"{query}\"\n\n"
        return header + "\n---\n".join(output_parts)

    except Exception as e:
        return f"Document search error: {str(e)}"
