"""
Document Research Subagent — uses FAISS vectorstore + think_tool pattern.

Follows the Think → Search → Think → Search → Respond workflow.
Each subagent gets its own isolated context window.
"""

from __future__ import annotations

from langgraph.prebuilt import create_react_agent

from config import get_llm, SUBAGENT_MODEL, DOC_SUBAGENT_SYSTEM, MAX_TOOL_CALLS_PER_SUBAGENT
from tools import DOC_TOOLS


def create_doc_subagent(task_objective: str, search_queries: list[str]) -> dict:
    """
    Create and run a document research subagent with Think → Search pattern.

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

## WORKFLOW (Think → Search → Think → Respond)

### 1. PENSE d'abord (think tool)
Utilise `think` pour planifier tes requêtes. Budget : 5-8 appels total.

### 2. Recherche documentaire
Lance 2-3 requêtes variées avec `document_retriever` :
- Requête 1 : termes directs de l'objectif
- Requête 2 : synonymes et termes connexes
- Requête 3 : concepts plus larges

### 3. PENSE et analyse (think tool)
Après chaque recherche, analyse les chunks retournés.

### 4. Complète par le web si nécessaire
Si les documents ne suffisent pas → `tavily_search` ou `duckduckgo_search`

### 5. PENSE final (think tool)
Vérifie la complétude avant de répondre.

## Format de sortie JSON
```json
{{
    "findings": "Découvertes structurées avec références aux documents",
    "sources": [{{"document": "nom_fichier.pdf", "page": "3", "snippet": "Extrait"}}],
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
