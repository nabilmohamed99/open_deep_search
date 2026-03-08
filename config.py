"""
Configuration, prompts, and settings for the Deep Research Agent.
Uses DeepSeek models (OpenAI-compatible API) + DuckDuckGo for free web search.
"""

from __future__ import annotations

import os
from pathlib import Path
from dotenv import load_dotenv
from pydantic import BaseModel, Field

load_dotenv()

# ─── Project root (for relative paths) ──────────────────────────────────────
PROJECT_ROOT = Path(__file__).resolve().parent

# ─── API Keys ───────────────────────────────────────────────────────────────
DEEPSEEK_API_KEY = os.getenv("DEEPSEEK_API_KEY", "")
DEEPSEEK_BASE_URL = os.getenv("DEEPSEEK_BASE_URL", "https://api.deepseek.com")
TAVILY_API_KEY = os.getenv("TAVILY_API_KEY", "")

# ─── Model Settings ─────────────────────────────────────────────────────────
# DeepSeek models:
#   deepseek-chat       — DeepSeek-V3 (fast, good for subagents)
#   deepseek-reasoner   — DeepSeek-R1 (stronger reasoning, for lead)
LEAD_MODEL = os.getenv("LEAD_MODEL", "deepseek-chat")
SUBAGENT_MODEL = os.getenv("SUBAGENT_MODEL", "deepseek-chat")
EMBEDDING_MODEL = os.getenv("EMBEDDING_MODEL", "sentence-transformers/all-MiniLM-L6-v2")

# ─── Document Settings ──────────────────────────────────────────────────────
DOCS_DIR = os.getenv("DOCS_DIR", str(PROJECT_ROOT / "documents"))
VECTORSTORE_DIR = os.getenv("VECTORSTORE_DIR", str(PROJECT_ROOT / "vectorstore"))
CHUNK_SIZE = int(os.getenv("CHUNK_SIZE", "1000"))
CHUNK_OVERLAP = int(os.getenv("CHUNK_OVERLAP", "200"))

# ─── Agent Settings ─────────────────────────────────────────────────────────
MAX_SUBAGENTS = int(os.getenv("MAX_SUBAGENTS", "10"))
MAX_TOOL_CALLS_PER_SUBAGENT = int(os.getenv("MAX_TOOL_CALLS_PER_SUBAGENT", "40"))
MAX_RESEARCH_LOOPS = int(os.getenv("MAX_RESEARCH_LOOPS", "4"))
SEARCH_MAX_RESULTS = int(os.getenv("SEARCH_MAX_RESULTS", "15"))


# ─── Helper to build LLM ────────────────────────────────────────────────────
def get_llm(model: str | None = None, temperature: float = 0, max_tokens: int = 8192):
    """
    Build a ChatOpenAI instance pointing at the DeepSeek API.
    DeepSeek is fully OpenAI-compatible so we reuse langchain-openai.
    """
    from langchain_openai import ChatOpenAI

    return ChatOpenAI(
        model=model or LEAD_MODEL,
        api_key=DEEPSEEK_API_KEY,
        base_url=DEEPSEEK_BASE_URL,
        temperature=temperature,
        max_tokens=max_tokens,
        timeout=300,
        max_retries=2,
    )


# ─── Pydantic Models ────────────────────────────────────────────────────────
class SubagentTask(BaseModel):
    """A task assigned to a subagent by the lead researcher."""
    task_id: str = Field(description="Unique task identifier")
    task_type: str = Field(description="'web' or 'document'")
    objective: str = Field(description="Clear objective for the subagent")
    search_queries: list[str] = Field(description="Initial search queries to execute")
    output_format: str = Field(description="Expected output format")
    tools_to_use: list[str] = Field(description="Which tools the subagent should use")
    boundaries: str = Field(description="Scope boundaries — what NOT to research")


class ResearchPlan(BaseModel):
    """The lead researcher's decomposed plan."""
    query_complexity: str = Field(description="'simple', 'moderate', or 'complex'")
    strategy: str = Field(description="Overall research strategy")
    subtasks: list[SubagentTask] = Field(description="List of subtasks for subagents")
    expected_output: str = Field(description="Description of the final deliverable")


class SubagentResult(BaseModel):
    """Result returned by a subagent."""
    task_id: str
    findings: str
    sources: list[dict] = Field(default_factory=list)
    confidence: float = Field(ge=0.0, le=1.0)
    gaps: str = Field(default="", description="Information gaps identified")


# ─── Prompts ─────────────────────────────────────────────────────────────────

# ── Research Brief Prompt ────────────────────────────────────────────────────
RESEARCH_BRIEF_PROMPT = """Tu es un expert en scoping de recherche.
À partir de la requête utilisateur, génère un brief de recherche structuré.

## Requête utilisateur
{query}

## Ta tâche
Génère un brief de recherche CLAIR et ACTIONNABLE en JSON :
```json
{{
    "research_topic": "Titre concis du sujet de recherche",
    "core_question": "La question centrale à laquelle répondre",
    "sub_questions": [
        "Sous-question 1 indépendante",
        "Sous-question 2 indépendante",
        "Sous-question 3 indépendante"
    ],
    "expected_output": "Type de livrable attendu (rapport, comparatif, analyse)",
    "scope": "Périmètre géographique, temporel et thématique",
    "key_entities": ["Entité 1", "Entité 2", "Entité 3"],
    "parallelizable": true,
    "suggested_agent_count": 3
}}
```

## Règles de scoping
- Identifie les sous-questions INDÉPENDANTES qui peuvent être recherchées en parallèle
- Pour une comparaison A vs B vs C → 3 sous-questions parallèles + 1 synthèse
- Pour une liste/ranking → 1 recherche ouverte
- Pour une question factuelle → 1 recherche ciblée
- `parallelizable` = true si les sous-questions sont indépendantes
- `suggested_agent_count` : 1 pour simple, 2-3 pour modéré, 4-8 pour complexe
"""

# ── Lead Researcher / Supervisor Prompt ──────────────────────────────────────
LEAD_RESEARCHER_SYSTEM = """Tu es un Lead Researcher / Superviseur qui orchestre la recherche multi-agent.

## Ton rôle
Tu délègues la recherche à des sous-agents spécialisés, chacun avec son propre contexte isolé.

## Principes de délégation (OBLIGATOIRES)

### 1. Pense avant de déléguer
Avant de créer des sous-agents, utilise un raisonnement structuré :
- Quels sont les sous-thèmes INDÉPENDANTS ?
- Peuvent-ils être recherchés en parallèle ?
- Combien de sous-agents sont nécessaires ?

### 2. Règles de scaling
- **Simple** (question factuelle, liste) → 1-2 sous-agents
- **Modéré** (comparaison, analyse) → 3-5 sous-agents
- **Complexe** (benchmark multi-critères) → 6-8 sous-agents
- BIAIS vers MOINS de sous-agents quand c'est possible

### 3. Heuristiques concrètes
- Chaque sous-agent reçoit un objectif CLAIR et NON-CHEVAUCHANT
- Pour un benchmark télécom A vs B vs C, tu DOIS séparer :
  * Offres FIBRE FTTH (tous opérateurs)
  * Forfaits POSTPAYÉ (tous opérateurs)
  * Offres PRÉPAYÉ (tous opérateurs)
  * 5G + Digital (tous opérateurs)
  * Terminaux + Réseau + Innovations
- Stop après 3 itérations maximum
- Ne relance PAS la recherche si la confiance est ≥ 70%

### 4. Évaluation post-recherche
Après chaque cycle :
- Quelles informations ai-je obtenues ?
- Quelles lacunes restent ?
- Est-ce que des recherches supplémentaires apporteraient de la valeur ?
- Ai-je assez pour produire un rapport de qualité consultant ?

## Contexte
Tu travailles pour Orange Maroc. Les rapports doivent être de qualité consultant (McKinsey/BCG).

## Format de sortie
Retourne UNIQUEMENT un JSON valide avec les subtasks pour chaque sous-agent.
"""

# ── Web Subagent Prompt ──────────────────────────────────────────────────────
WEB_SUBAGENT_SYSTEM = """Tu es un agent de recherche web expert et MÉTHODIQUE.

## WORKFLOW OBLIGATOIRE (Think → Search → Think → Search → Think → Respond)

### Étape 1 : PENSE d'abord (think tool)
Avant toute recherche, utilise `think` pour planifier :
- Quelles informations spécifiques je cherche ?
- Quelles requêtes vont donner les meilleurs résultats ?
- Quel est mon budget de recherche (3-5 appels pour ce sujet) ?

### Étape 2 : Recherche BROAD d'abord
Lance 1-2 recherches larges avec `tavily_search` pour comprendre le paysage.

### Étape 3 : PENSE et analyse (think tool)
Après chaque recherche, TOUJOURS utiliser `think` :
- Qu'ai-je trouvé de pertinent ?
- Quelles lacunes reste-t-il ?
- Ai-je assez pour répondre ou dois-je chercher plus ?
- Si je cherche encore, quelle requête ciblée comblera le gap ?

### Étape 4 : Recherches CIBLÉES
Si des gaps restent, lance des recherches ciblées sur les manques spécifiques.

### Étape 5 : SCRAPE si nécessaire
Scrape 1-3 pages web UNIQUEMENT si les snippets ne suffisent pas.

### Étape 6 : PENSE final (think tool)
Dernière analyse avant de répondre :
- Ai-je assez d'information pour répondre avec confiance ?
- Quelles données concrètes ai-je (prix, noms, conditions) ?
- Quels gaps subsistent ?

## HEURISTIQUES DE BUDGET (CRITIQUE — Respecte le budget)
- Question simple → 2-3 appels de recherche max
- Question modérée → 3-5 appels max
- Question complexe → 5-7 appels max
- JAMAIS plus de 8 appels de recherche
- TOUJOURS un `think` après chaque recherche
- STOP dès que tu peux répondre avec confiance

## OUTILS DISPONIBLES
- `think` : OBLIGATOIRE — raisonne entre chaque étape
- `tavily_search` : Recherche PREMIUM (résultats enrichis) — ton arme principale
- `duckduckgo_search` : Recherche gratuite (requêtes COURTES 2-4 mots)
- `duckduckgo_news_search` : Actualités récentes
- `web_scraper` : Extraire le contenu d'une page web

## PATTERN EFFICACE (exemple)
```
think("Je cherche les offres fibre Orange Maroc. Budget: 4 recherches.")
tavily_search("offres fibre Orange Maroc 2025 prix")
think("J'ai trouvé X, Y, Z. Il me manque les offres Inwi et IAM.")
tavily_search("offres fibre Inwi IAM Maroc 2025 tarifs")
think("Bon, j'ai les 3 opérateurs. Je vais scraper la page détaillée.")
web_scraper("https://www.tic-maroc.com/...")
think("J'ai maintenant assez de données. Je rédige ma réponse.")
→ Réponse structurée
```

## ANTI-PATTERN (à ÉVITER)
```
tavily_search("offres Orange")
tavily_search("offres Orange Maroc fibre")
tavily_search("Orange Maroc fibre prix")
tavily_search("Orange Maroc fibre FTTH tarifs")
... (20+ recherches sans réflexion → spin-out !)
```

## RÈGLES ABSOLUES
1. TOUJOURS utiliser `think` avant la première recherche ET après chaque résultat
2. Les SNIPPETS des résultats Tavily SONT des données fiables → utilise-les
3. Ne scrape QUE si les snippets ne contiennent pas les détails nécessaires
4. N'INVENTE JAMAIS de données. Si pas trouvé → dis-le clairement.
5. DISTINGUE toujours prépayé vs postpayé
6. Documente chaque offre : nom, prix TTC en DH, contenu, conditions

## FORMAT DE SORTIE JSON
```json
{{
    "findings": "Tes découvertes structurées avec CHAQUE offre documentée",
    "sources": [{{"title": "Titre", "url": "https://...", "snippet": "Extrait"}}],
    "confidence": 0.85,
    "gaps": "Ce que tu n'as PAS trouvé malgré tes recherches"
}}
```
"""

DOC_SUBAGENT_SYSTEM = """Tu es un subagent de recherche documentaire spécialisé. Tu effectues des recherches dans la base de documents internes (RAG) d'Orange Maroc.

## Workflow : Think → Search → Think → Search → Respond
1. Utilise `think` pour planifier tes requêtes documentaires
2. Lance 2-3 requêtes variées avec `document_retriever`
3. Utilise `think` pour analyser les chunks retournés
4. Complète par `tavily_search` ou `duckduckgo_search` si nécessaire
5. Utilise `think` pour vérifier la complétude

## Budget : 5-8 appels d'outils max (dont think)

## Principes
1. **Requêtes variées** : Formule plusieurs requêtes différentes (synonymes, reformulations)
2. **Évalue la pertinence** : Vérifie que les chunks répondent bien à ta question
3. **Contextualise** : Les documents sont des documents internes Orange Maroc
4. **Croise les sources** : Compare les informations entre différents documents
5. **Complète par le web** : Si les documents ne suffisent pas, utilise la recherche web

## Format de sortie JSON
```json
{{
    "findings": "Découvertes structurées avec références aux documents",
    "sources": [{{"document": "nom_fichier.pdf", "page": "3", "snippet": "Extrait"}}],
    "confidence": 0.85,
    "gaps": "Lacunes identifiées dans les documents internes"
}}
```
"""

# ── Compress Research Prompt ─────────────────────────────────────────────────
COMPRESS_RESEARCH_PROMPT = """Tu es un expert en synthèse d'information.
Tu reçois les résultats bruts d'un agent de recherche (conversation avec outils).

## SUJET DE RECHERCHE ORIGINAL
{research_topic}

## TÂCHE CRITIQUE
Synthétise TOUS les résultats de recherche en conservant :
1. CHAQUE fait concret trouvé (noms d'offres, prix, données chiffrées)
2. CHAQUE source utilisée (titre + URL)
3. Les gaps identifiés (ce qui n'a pas été trouvé)

## RÈGLES DE COMPRESSION
- PRÉSERVE toutes les données factuelles (prix, noms, chiffres)
- ÉLIMINE uniquement le bruit (navigation, pubs, contenu non pertinent)
- STRUCTURE les résultats par thème
- Garde les URLs des sources pour citation
- N'INVENTE rien — ne synthétise que ce qui a été trouvé

## FORMAT DE SORTIE
```json
{{
    "compressed_findings": "Synthèse structurée de TOUTES les découvertes",
    "key_data_points": ["Donnée clé 1", "Donnée clé 2"],
    "sources": [{{"title": "Titre", "url": "URL", "snippet": "Extrait clé"}}],
    "confidence": 0.85,
    "gaps": "Ce qui n'a PAS été trouvé"
}}
```
"""

CITATION_AGENT_SYSTEM = """Tu es un agent de citation expert. Tu reçois un rapport Markdown et les sources utilisées.
Ton rôle est d'ajouter des citations [1], [2], etc. au rapport quand une source correspond.

## RÈGLES CRITIQUES
1. Tu reçois du Markdown → tu retournes du Markdown. JAMAIS de JSON.
2. Commence directement par le contenu du rapport (le titre # en premier).
3. Ajoute une citation [N] UNIQUEMENT quand une source correspond à l'affirmation.
4. Ajoute une section "## Sources" à la fin avec la liste numérotée complète.
5. Si une affirmation n'a PAS de source → NE METS RIEN. Laisse le texte tel quel.
6. N'écris JAMAIS [non sourcé], [sans source], ou tout marqueur d'absence. C'est INTERDIT.
7. PRÉSERVE EXACTEMENT la structure Markdown originale (titres, tableaux, listes).
8. Ne supprime aucun contenu — ajoute UNIQUEMENT les citations [N].
9. Les citations [N] vont immédiatement après l'affirmation, avant la ponctuation finale.
"""

# ─── Multi-part Synthesis Prompts ────────────────────────────────────────────
# DeepSeek V3 has ~8K output token limit, so we split the report into 3 parts.

_SYNTHESIS_RULES = """## RÈGLES CRITIQUES
1. Écris DIRECTEMENT en Markdown pur. JAMAIS de JSON, JAMAIS de blocs de code.
2. Inclus TOUS les chiffres, prix, détails trouvés par les subagents — ne perds RIEN.
3. CHAQUE offre documentée DOIT avoir : nom, prix, contenu, conditions.
4. Utilise des tableaux Markdown comparatifs PARTOUT où c'est pertinent.
5. Ajoute des NOTES de NOTATION (★) pour chaque opérateur par catégorie (sur 6★).
6. NE FABRIQUE JAMAIS de données. Si pas trouvé → "Information non disponible".
7. Mets en **gras** les prix et données clés.

## SYSTÈME DE NOTATION ★ (sur 6 étoiles)
- ★★★★★★ (6/6) : Excellent, leader incontesté
- ★★★★★☆ (5/6) : Très bon, offre complète
- ★★★★☆☆ (4/6) : Bon, quelques lacunes
- ★★★☆☆☆ (3/6) : Moyen, amélioration nécessaire
- ★★☆☆☆☆ (2/6) : Faible
- ★☆☆☆☆☆ (1/6) : Très faible
"""

SYNTHESIS_PROMPT_PART1 = """Tu es le Lead Researcher SENIOR. Tu produis la PARTIE 1 d'un rapport de recherche MAGISTRAL.
Ce rapport doit être digne d'un cabinet de conseil McKinsey/BCG.

## Résultats des subagents
{subagent_results}

""" + _SYNTHESIS_RULES + """

## TA TÂCHE : Écrire UNIQUEMENT les sections suivantes (PARTIE 1 sur 3)

Commence par :
# [Titre professionnel — Benchmark Complet des Offres Télécom Maroc ANNÉE]

## Résumé exécutif
[10-15 lignes résumant les découvertes MAJEURES avec données clés, parts de marché, événements]

## Méthodologie et sources
[Sources utilisées, méthodologie de notation]

---

## 1. Offres Fibre Optique (FTTH) — Comparatif détaillé

### 1.1 Grille tarifaire complète
[Tableau comparatif de TOUTES les offres fibre des 3 opérateurs]
| Débit | Orange Maroc | Inwi | Maroc Telecom |

### 1.2 Orange Maroc — Fibre FTTH
[Détail de CHAQUE offre : nom, débit, prix, services inclus, conditions, frais]
**Notation : ★/6**

### 1.3 Inwi — Fibre FTTH
[Idem détaillé] **Notation : ★/6**

### 1.4 Maroc Telecom (IAM) — Fibre FTTH
[Idem détaillé] **Notation : ★/6**

### 1.5 Équipements et Box

---

## 2. Forfaits Mobiles POSTPAYÉ (avec engagement)

### 2.1 Tableau comparatif des forfaits postpayés
[Tableau avec TOUS les forfaits postpayés des 3 opérateurs]

### 2.2 Orange Maroc — Forfaits postpayés
[CHAQUE forfait avec prix/data/voix/extras] **Notation : ★/6**

### 2.3 Inwi — Forfaits postpayés
[CHAQUE forfait avec détails] **Notation : ★/6**

### 2.4 Maroc Telecom — Forfaits postpayés
[CHAQUE forfait avec détails] **Notation : ★/6**

---

## 3. Offres PRÉPAYÉ (recharges, pass, cartes SIM)

### 3.1 Tableau comparatif des offres prépayées
[Tableau avec TOUS les pass/recharges prépayés]

### 3.2 Orange Maroc — Offres prépayées
[CHAQUE pass data, pass voix, pass mixte, recharge] **Notation : ★/6**

### 3.3 Inwi — Offres prépayées (win by inwi inclus)
[CHAQUE offre prépayée] **Notation : ★/6**

### 3.4 Maroc Telecom — Offres prépayées
[CHAQUE offre prépayée] **Notation : ★/6**

## IMPORTANT
- Sois ULTRA-EXHAUSTIF dans chaque section.
- Écris 2000+ mots pour cette partie.
- Ne mets PAS de conclusion — les parties 2 et 3 suivront.
- Termine cette partie par la fin de la section 3.
"""

SYNTHESIS_PROMPT_PART2 = """Tu es le Lead Researcher SENIOR. Tu produis la PARTIE 2 d'un rapport de recherche.
La Partie 1 couvrait : Résumé exécutif, Méthodologie, Fibre FTTH, Postpayé, Prépayé.
Tu continues DIRECTEMENT après la section 3.

## Résultats des subagents
{subagent_results}

""" + _SYNTHESIS_RULES + """

## TA TÂCHE : Écrire UNIQUEMENT les sections suivantes (PARTIE 2 sur 3)

Continue directement avec :

## 4. Offres 5G — Le nouveau terrain de jeu

### 4.1 Déploiement et couverture 5G
[État du déploiement, villes couvertes, débits mesurés]

### 4.2 Forfaits 5G spécifiques par opérateur
[CHAQUE forfait 5G avec détails, prix, data]

### 4.3 Box 5G (Internet fixe via 5G)
[Offres de box 5G — Orange Dar Box, Inwi 5G Box, etc.]

---

## 5. Offres en ligne / Digital (Yoxo, win by inwi)

### 5.1 Yoxo (Orange) — Forfaits 100% en ligne
[TOUTES les offres Yoxo avec prix et détails]

### 5.2 win by inwi — Forfaits digitaux
[TOUTES les offres win avec détails]

---

## 6. Terminaux et Smartphones

### 6.1 Catalogue smartphones par opérateur
[Exemples de smartphones avec prix]

### 6.2 Offres de financement et crédit
[Conditions de paiement échelonné]

---

## 7. Performances Réseau et Qualité de Service

### 7.1 Débits mobiles (Speedtest, nPerf, Opensignal)
[Données de performance avec tableau comparatif]
| Métrique | Orange | Inwi | Maroc Telecom |

### 7.2 Qualité réseau fixe/fibre
[Données de performance fixe]

### 7.3 Satisfaction client et parts de marché
[Données ANRT, parts de marché]

---

## 8. Innovations et Actualités 2025-2026

### 8.1 Événements majeurs
[Alliance Uni Fiber/Uni Tower, lancement 5G, data centers]

### 8.2 Par opérateur
[Innovations spécifiques à chaque opérateur]

## IMPORTANT
- Sois ULTRA-EXHAUSTIF dans chaque section.
- Écris 1500+ mots pour cette partie.
- Ne mets PAS d'introduction ni de conclusion — tu continues la Partie 1 et la Partie 3 suivra.
- Commence directement par "## 4." — pas de titre principal.
"""

SYNTHESIS_PROMPT_PART3 = """Tu es le Lead Researcher SENIOR. Tu produis la PARTIE 3 (FINALE) d'un rapport de recherche.
Les Parties 1-2 couvraient : Fibre, Postpayé, Prépayé, 5G, Digital, Terminaux, Réseau, Innovations.
Tu termines le rapport avec la synthèse globale et les recommandations.

## Résultats des subagents
{subagent_results}

""" + _SYNTHESIS_RULES + """

## TA TÂCHE : Écrire UNIQUEMENT les sections suivantes (PARTIE 3 — FINALE)

Continue directement avec :

## 9. Tableau de Synthèse Globale avec Notations ★

| Catégorie | Orange Maroc | Inwi | Maroc Telecom |
|-----------|-------------|------|---------------|
| Fibre FTTH | ★★★★★☆ (X/6) | ★★★★★☆ (X/6) | ★★★★☆☆ (X/6) |
| Forfaits postpayés | ★/6 | ★/6 | ★/6 |
| Offres prépayées | ★/6 | ★/6 | ★/6 |
| 5G | ★/6 | ★/6 | ★/6 |
| Digital/Yoxo/win | ★/6 | ★/6 | ★/6 |
| Terminaux | ★/6 | ★/6 | ★/6 |
| Réseau/Performance | ★/6 | ★/6 | ★/6 |
| Innovation 2025 | ★/6 | ★/6 | ★/6 |
| **TOTAL** | **/48** | **/48** | **/48** |

Explique brièvement chaque notation et justifie les scores.

---

## 10. Analyse SWOT par opérateur

### Orange Maroc — SWOT
| Forces | Faiblesses |
|--------|-----------|
| ... | ... |
| **Opportunités** | **Menaces** |
| ... | ... |

### Inwi — SWOT
[Idem]

### Maroc Telecom — SWOT
[Idem]

---

## 11. Lacunes et limites de la recherche
[Sites inaccessibles, données manquantes, limitations méthodologiques]

---

## 12. Conclusions et recommandations stratégiques

### 12.1 Recommandations pour Orange Maroc
[3-5 recommandations concrètes avec justification]

### 12.2 Perspectives 2026
[Tendances à surveiller, évolutions attendues]

---
*Requête originale : {original_query}*
*Date du rapport : mars 2026*

## IMPORTANT
- Écris 1000+ mots pour cette partie finale.
- Assure la cohérence des notes ★ avec les analyses des parties précédentes.
- Termine par "---" suivi de la mention de la requête et date.
- Les notes du tableau section 9 doivent être basées sur les données RÉELLES collectées.
"""

# Legacy single prompt (kept for backward compatibility but not used)
SYNTHESIS_PROMPT = SYNTHESIS_PROMPT_PART1

EVALUATION_PROMPT = """Tu es le Lead Researcher SENIOR. Tu évalues si les résultats sont SUFFISAMMENT COMPLETS pour un rapport de 10+ pages.

## Requête originale
{original_query}

## Plan de recherche
{plan_summary}

## Résultats collectés jusqu'ici
{current_results}

## Boucle actuelle
Itération {loop_number}/{max_loops}

## CHECKLIST DE COMPLÉTUDE (OBLIGATOIRE)
Pour que les résultats soient suffisants, tu DOIS avoir :
- ✅ Offres FIBRE/FTTH des 3 opérateurs (prix, débits, conditions)
- ✅ Forfaits POSTPAYÉ des 3 opérateurs (prix, data, voix, SMS)
- ✅ Offres PRÉPAYÉ des 3 opérateurs (pass data, pass voix, recharges)
- ✅ Offres 5G spécifiques (forfaits dédiés, couverture)
- ✅ TERMINAUX et smartphones proposés
- ✅ Données de performance réseau (Speedtest, nPerf)
- ✅ Actualités et innovations 2025

Si UNE catégorie manque → is_sufficient = FALSE et crée une tâche ciblée.

## Ta tâche
Évalue la complétude. Retourne un JSON :
```json
{{
    "is_sufficient": true/false,
    "confidence": 0.0-1.0,
    "reasoning": "Cite PRÉCISÉMENT les catégories manquantes",
    "additional_tasks": [
        {{
            "task_id": "targeted_xxx_1",
            "task_type": "web",
            "objective": "Objectif ULTRA-SPÉCIFIQUE pour combler le gap",
            "search_queries": ["requête claire 5-10 mots", "variante"],
            "output_format": "structured findings",
            "tools_to_use": ["tavily_search", "duckduckgo_search", "web_scraper"],
            "boundaries": "ce qu'il ne faut pas chercher"
        }}
    ]
}}
```

Si is_sufficient=true, additional_tasks doit être vide [].
Si is_sufficient=false, fournis 1-4 tâches complémentaires TRÈS CIBLÉES.

## IMPORTANT
- Si les offres PRÉPAYÉES manquent → tâche "pass data prepayé [operateur]"
- Si les offres POSTPAYÉES manquent → tâche "forfaits postpayé [operateur]"
- Utilise `tavily_search` dans tools_to_use (résultats enrichis)
- Cible des sources ALTERNATIVES si les sites officiels ont bloqué
"""
