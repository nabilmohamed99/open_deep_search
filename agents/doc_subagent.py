"""
Document Research Subagent — uses the FAISS vectorstore retriever
to find information in internal Orange Maroc documents.

Can also fall back to web search if document coverage is insufficient.
"""

from __future__ import annotations

from langgraph.prebuilt import create_react_agent

from config import get_llm, SUBAGENT_MODEL, DOC_SUBAGENT_SYSTEM, MAX_TOOL_CALLS_PER_SUBAGENT
from tools import DOC_TOOLS


def create_doc_subagent(task_objective: str, search_queries: list[str]) -> dict:
    """
    Create and run a document research subagent.

    The subagent searches the FAISS vectorstore for relevant chunks
    from internal documents, and can complement with web search.

    Args:
        task_objective: What this subagent should research in the documents.
        search_queries: Initial retrieval queries.

    Returns:
        Dict with 'raw_response' and 'task_objective'.
    """
    llm = get_llm(
        model=SUBAGENT_MODEL,
        temperature=0,
        max_tokens=4096,
    )

    agent = create_react_agent(
        model=llm,
        tools=DOC_TOOLS,
        prompt=DOC_SUBAGENT_SYSTEM,
    )

    task_prompt = f"""## Objectif de recherche documentaire
{task_objective}

## Requêtes de recherche suggérées
{chr(10).join(f'- {q}' for q in search_queries)}

## Instructions
1. Commence par chercher dans les documents internes avec `document_retriever`
2. Utilise des requêtes VARIÉES : synonymes, reformulations, termes connexes
3. Pour chaque requête, examine attentivement les chunks retournés
4. Si les documents internes ne couvrent pas suffisamment le sujet, utilise `duckduckgo_search` pour compléter
5. Maximum {MAX_TOOL_CALLS_PER_SUBAGENT} appels d'outils

## Stratégie de requêtes documentaires
- Requête 1 : termes directs de l'objectif
- Requête 2 : synonymes et termes connexes
- Requête 3 : concepts plus larges englobant le sujet
- Exemple : pour "automatisation service client"
  → "automatisation service client"
  → "chatbot support technique"
  → "IA relation client digital"

## Format de sortie
Termine en fournissant tes résultats sous cette forme JSON :
```json
{{
    "findings": "Tes découvertes structurées avec références aux documents",
    "sources": [{{"document": "nom_fichier.pdf", "page": "3", "snippet": "Extrait pertinent"}}],
    "confidence": 0.85,
    "gaps": "Ce qui manque dans les documents internes"
}}
```
"""

    try:
        result = agent.invoke({"messages": [("user", task_prompt)]})
        final_message = result["messages"][-1].content
        return {
            "raw_response": final_message,
            "task_objective": task_objective,
        }
    except Exception as e:
        return {
            "raw_response": f"Document subagent error: {str(e)}",
            "task_objective": task_objective,
        }
