"""
Web Research Subagent — Think → Search → Think → Search → Compress pattern.

Architecture follows the efficient research agent pattern:
  1. LLM Decision Node: Analyzes state, decides tool calls or final response
  2. Tool Execution Node: Executes search tools when LLM decides more info needed
  3. Research Compression: Summarizes findings after agent completes
  4. Think Tool: Forces explicit reasoning between searches (prevents spin-out)

Each subagent gets its own ISOLATED context window.
"""

from __future__ import annotations

from langgraph.prebuilt import create_react_agent

from config import (
    get_llm,
    SUBAGENT_MODEL,
    WEB_SUBAGENT_SYSTEM,
    COMPRESS_RESEARCH_PROMPT,
    MAX_TOOL_CALLS_PER_SUBAGENT,
)
from tools import WEB_TOOLS


def _compress_research(raw_response: str, task_objective: str) -> str:
    """
    Compress research findings to extract key information and reduce noise.

    This is critical context engineering — raw tool outputs contain excessive
    noise (navigation, ads, boilerplate). Compression preserves facts while
    reducing token count for the synthesis stage.

    We reinforce the compression task with the original research topic to
    prevent task drift during compression (long context can cause the LLM
    to lose sight of instructions).
    """
    # Only compress if response is long enough to benefit
    if len(raw_response) < 2000:
        return raw_response

    try:
        compress_llm = get_llm(
            model=SUBAGENT_MODEL,
            temperature=0,
            max_tokens=4096,
        )

        compress_prompt = COMPRESS_RESEARCH_PROMPT.format(
            research_topic=task_objective,
        )

        # Reinforcement message — restates the topic at compression time
        # to prevent the LLM from losing sight of what matters
        human_msg = (
            f"Voici les résultats bruts de la recherche sur : "
            f"'{task_objective}'\n\n"
            f"IMPORTANT : Préserve TOUTES les informations pertinentes "
            f"pour cette question spécifique. Les données complètes sont "
            f"critiques pour la génération du rapport final.\n\n"
            f"--- RÉSULTATS BRUTS ---\n{raw_response}"
        )

        response = compress_llm.invoke([
            ("system", compress_prompt),
            ("user", human_msg),
        ])
        return response.content.strip()

    except Exception:
        # If compression fails, return raw (better than losing data)
        return raw_response


def create_web_subagent(task_objective: str, search_queries: list[str]) -> dict:
    """
    Create and run a web research subagent with Think → Search → Think pattern.

    The subagent uses the think tool to reason between searches,
    preventing the "spin-out" problem of excessive tool calls.

    Args:
        task_objective: What this subagent should research.
        search_queries: Initial queries to start with.

    Returns:
        Dict with 'raw_response' and 'task_objective'.
    """
    llm = get_llm(
        model=SUBAGENT_MODEL,
        temperature=0,
        max_tokens=8192,
    )

    # Build the ReAct agent with web tools (think_tool is first in the list)
    agent = create_react_agent(
        model=llm,
        tools=WEB_TOOLS,
        prompt=WEB_SUBAGENT_SYSTEM,
    )

    # Construct the task prompt with think-first heuristics
    task_prompt = f"""## Objectif de recherche
{task_objective}

## Requêtes de recherche initiales suggérées
{chr(10).join(f'- {q}' for q in search_queries)}

## WORKFLOW À SUIVRE (OBLIGATOIRE)

### 1. PENSE d'abord (think tool)
Utilise `think` pour planifier ta stratégie de recherche :
- Quelles informations spécifiques je cherche ?
- Quelles requêtes vont donner les meilleurs résultats ?
- Mon budget : 5-7 appels de recherche pour ce sujet

### 2. Recherche LARGE d'abord
Lance 1-2 `tavily_search` avec des requêtes larges et spécifiques (5-10 mots).

### 3. PENSE et analyse (think tool — OBLIGATOIRE après chaque recherche)
Utilise `think` pour analyser :
- Qu'ai-je trouvé ? Quelles données concrètes (prix, noms, conditions) ?
- Quels gaps restent ? Quelles offres me manquent ?
- Ai-je assez pour répondre avec confiance ?

### 4. Recherches CIBLÉES pour combler les gaps
Si des informations manquent, lance des recherches ciblées.
Utilise `duckduckgo_search` avec des requêtes COURTES (2-4 mots).

### 5. SCRAPE uniquement si nécessaire
Scrape 1-2 pages SEULEMENT si les snippets ne suffisent pas.
Si un site timeout → PASSE AU SUIVANT immédiatement.

### 6. PENSE final avant de conclure (think tool)
Dernière analyse : ai-je assez pour une réponse complète et confiante ?

## BUDGET STRICT
- Maximum {MAX_TOOL_CALLS_PER_SUBAGENT} appels d'outils AU TOTAL
- Dont 3-4 `think` (obligatoires : début, milieu, fin)
- Dont 3-5 recherches (tavily_search + duckduckgo_search)
- Dont 0-2 scrapes (web_scraper — seulement si nécessaire)
- STOP dès que tu as assez d'informations

## Sources alternatives si sites officiels bloqués
- medias24.com, tic-maroc.com, challenge.ma, telquel.ma
- boutique.orange.ma, inwi.ma/fr/particuliers
- concli.com, mybestsim.com, duga.ma

## Format de sortie JSON
```json
{{
    "findings": "Découvertes structurées avec chaque offre documentée (nom, prix, contenu, conditions)",
    "sources": [{{"title": "Titre", "url": "https://...", "snippet": "Extrait pertinent"}}],
    "confidence": 0.85,
    "gaps": "Ce que tu n'as PAS trouvé malgré tes recherches"
}}
```
"""

    try:
        # Run the ReAct agent (llm_call ↔ tool_node loop)
        result = agent.invoke({"messages": [("user", task_prompt)]})
        raw_response = result["messages"][-1].content

        # Compress research findings (context engineering)
        compressed = _compress_research(raw_response, task_objective)

        return {
            "raw_response": compressed,
            "task_objective": task_objective,
        }
    except Exception as e:
        return {
            "raw_response": f"Subagent error: {str(e)}",
            "task_objective": task_objective,
        }
