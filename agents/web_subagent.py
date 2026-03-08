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
        max_tokens=8192,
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

## INSTRUCTIONS CRITIQUES — TU ES LE MEILLEUR CHERCHEUR AU MONDE
Tu as {MAX_TOOL_CALLS_PER_SUBAGENT} appels d'outils maximum. UTILISE-EN AU MOINS 15-20.

### Phase 1 : Recherche Tavily PREMIUM (4-5 appels MINIMUM)
1. Lance `tavily_search` avec ta première requête (5-10 mots, claire et spécifique)
2. Lance une 2ème `tavily_search` avec une reformulation/angle différent
3. Lance une 3ème `tavily_search` ciblant les PRIX et TARIFS spécifiquement
4. Lance une 4ème `tavily_search` pour les offres PRÉPAYÉES si pertinent
5. OPTIONNEL: 5ème `tavily_search` en anglais ou avec des synonymes

### Phase 2 : Complément DuckDuckGo (3-4 appels)
6. Lance `duckduckgo_search` avec des requêtes COURTES (2-4 mots)
7. Lance `duckduckgo_news_search` pour les actualités récentes
8. Reformule et relance si besoin

### Phase 3 : Scraping AGRESSIF (3-5 appels)
9. Scrape les 3-5 URLs les PLUS pertinentes avec `web_scraper`
10. Cible en priorité les PAGES PRODUITS et PAGES TARIFS
11. Si un site timeout → passe au suivant immédiatement
12. Si sites officiels inaccessibles → scrape les alternatives :
    - medias24.com, challenge.ma, tic-maroc.com, telquel.ma
    - concli.com, allosupport.ma, mybestsim.com, duga.ma
    - yoxo.ma (forfaits digitaux Orange)
    - boutique.orange.ma, inwi.ma/fr/particuliers

### Phase 4 : Affinage et complétude (3-5 appels)
13. Relance Tavily/DuckDuckGo sur ce qui MANQUE encore
14. Cherche spécifiquement : "prépayé", "recharge", "pass data", "sans engagement"
15. Essaie en français ET en anglais
16. Cherche sur forums : "bladi.net", "forum maroc telecom"

## CE QUE TU DOIS TROUVER (checklist)
✅ CHAQUE offre avec son nom exact
✅ CHAQUE prix en DH (TTC)
✅ Contenu de chaque offre : Go de data, heures d'appels, SMS
✅ Type : prépayé OU postpayé (OBLIGATOIRE)
✅ Extras : WhatsApp inclus, roaming, streaming
✅ Conditions : engagement, frais d'activation, FUP (fair use policy)
✅ Offres spéciales / promotions en cours

## RÈGLES ABSOLUES
- `tavily_search` est ton arme PRINCIPALE — 4 à 5 appels MINIMUM
- `duckduckgo_search` en COMPLÉMENT (requêtes COURTES)
- `web_scraper` pour extraire les DÉTAILS des pages web (3-5 pages)
- Un prix vu dans un snippet Tavily ou DuckDuckGo EST FIABLE → utilise-le
- Si `web_scraper` timeout → PASSE AU SUIVANT immédiatement
- N'INVENTE JAMAIS de données. Si pas trouvé, dis-le.
- DISTINGUE toujours prépayé vs postpayé

## Format de sortie JSON
```json
{{
    "findings": "Tes découvertes ULTRA-DÉTAILLÉES avec CHAQUE offre, CHAQUE prix, type prépayé/postpayé",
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
