"""
Web Research Subagent — uses Tavily (premium) + DuckDuckGo (free) + Playwright scraper
to find information on the internet.

Each subagent gets its own context window and operates independently.
"""

from __future__ import annotations

from langgraph.prebuilt import create_react_agent

from config import get_llm, SUBAGENT_MODEL, WEB_SUBAGENT_SYSTEM, MAX_TOOL_CALLS_PER_SUBAGENT
from tools import WEB_TOOLS


def create_web_subagent(task_objective: str, search_queries: list[str]) -> dict:
    """
    Create and run a web research subagent.

    The subagent uses DuckDuckGo (free) to search the web and can
    scrape individual pages for deeper content.

    Args:
        task_objective: What this subagent should research.
        search_queries: Initial queries to start with.

    Returns:
        Dict with 'raw_response' and 'task_objective'.
    """
    llm = get_llm(
        model=SUBAGENT_MODEL,
        temperature=0,
        max_tokens=4096,
    )

    # Build the ReAct agent with web tools
    agent = create_react_agent(
        model=llm,
        tools=WEB_TOOLS,
        prompt=WEB_SUBAGENT_SYSTEM,
    )

    # Construct the task prompt with clear instructions
    task_prompt = f"""## Objectif de recherche
{task_objective}

## Requêtes de recherche initiales suggérées
{chr(10).join(f'- {q}' for q in search_queries)}

## INSTRUCTIONS CRITIQUES — LIS ATTENTIVEMENT
Tu as {MAX_TOOL_CALLS_PER_SUBAGENT} appels d'outils maximum. UTILISE-EN AU MOINS 8-10.

### Phase 1 : Recherche Tavily PREMIUM (2-3 appels)
1. Lance `tavily_search` EN PREMIER avec des requêtes claires (5-10 mots) — il retourne des résultats RICHES avec contenu extrait
2. Tavily donne souvent assez de données pour répondre — lis attentivement les résultats

### Phase 2 : Complément DuckDuckGo (2-3 appels)
3. Lance `duckduckgo_search` avec des requêtes COURTES (2-4 mots) pour compléter
4. Lance `duckduckgo_news_search` pour les actualités récentes
5. Si aucun résultat → reformule (synonymes, français ET anglais)

### Phase 3 : Scraping ciblé (2-3 appels)
6. Scrape les 2-3 URLs les PLUS prometteuses avec `web_scraper`
7. Si un site timeout → passe au suivant, ne perds pas de temps
8. Si sites officiels inaccessibles → cherche sur les alternatives :
   - Sites de presse : medias24.com, challenge.ma, leseco.ma, telquel.ma
   - Comparatifs : forfait.ma
   - Forums : forum.bladi.net

### Phase 4 : Affinage (2-3 appels)
9. Si tu manques encore de détails, relance Tavily et DuckDuckGo avec des reformulations
10. Essaie en français ET en anglais
11. Cherche des synonymes ("tarif" au lieu de "prix", "abonnement" au lieu de "forfait")

## RÈGLES ABSOLUES
- `tavily_search` est ton arme PRINCIPALE — résultats riches avec contenu extrait
- `duckduckgo_search` en COMPLÉMENT (requêtes COURTES : 2-4 mots MAX)
- Les SNIPPETS des résultats de recherche (Tavily ou DuckDuckGo) SONT des données VALIDES — un prix vu dans un snippet EST fiable
- Si `web_scraper` timeout sur un site → PASSE AU SUIVANT, ne perds pas de temps
- Tu DOIS trouver des chiffres concrets (prix en DH, débits en Mbps, noms de forfaits)
- N'INVENTE JAMAIS de données. Si tu ne trouves pas un prix, dis-le clairement.

## Format de sortie
Termine en fournissant tes résultats sous cette forme JSON :
```json
{{
    "findings": "Tes découvertes DÉTAILLÉES avec tous les prix/chiffres/noms trouvés",
    "sources": [{{"title": "Titre", "url": "https://...", "snippet": "Extrait pertinent"}}],
    "confidence": 0.85,
    "gaps": "Ce que tu n'as PAS trouvé malgré tes recherches"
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
            "raw_response": f"Subagent error: {str(e)}",
            "task_objective": task_objective,
        }
