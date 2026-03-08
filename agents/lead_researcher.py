"""
Lead Researcher Agent — LangGraph orchestrator with iterative research loop.

Architecture: proper LangGraph StateGraph with:
  • TypedDict state + Annotated reducers (operator.add for lists)
  • RunnableConfig passed through graph nodes
  • Send() for dynamic fan-out to parallel subagents
  • Command() for graph-internal routing decisions
  • Conditional edges for the evaluate→loop/synthesize decision
  • Think tool pattern for explicit reasoning
  • Research compression to manage context window
  • Research brief for scoped planning

Flow:
  START → write_research_brief
        → plan_research
        → fan_out_subagents  (uses Send to spawn N parallel workers)
        → collect_results    (reducer merges all worker outputs)
        → evaluate_results
              ├─ (need more) → fan_out_subagents  (loop)
              └─ (sufficient) → synthesize_results → add_citations → END
"""

from __future__ import annotations

import operator
from typing import Annotated, Any, Literal
from concurrent.futures import ThreadPoolExecutor, as_completed

from typing_extensions import TypedDict
from langchain_core.runnables import RunnableConfig
from langgraph.graph import StateGraph, START, END
from langgraph.types import Send, Command

from config import (
    get_llm,
    LEAD_MODEL,
    SUBAGENT_MODEL,
    LEAD_RESEARCHER_SYSTEM,
    RESEARCH_BRIEF_PROMPT,
    SYNTHESIS_PROMPT_PART1,
    SYNTHESIS_PROMPT_PART2,
    SYNTHESIS_PROMPT_PART3,
    EVALUATION_PROMPT,
    MAX_SUBAGENTS,
    MAX_RESEARCH_LOOPS,
)
from agents.web_subagent import create_web_subagent
from agents.doc_subagent import create_doc_subagent
from agents.citation_agent import add_citations
from utils.memory import AgentMemory
from utils.helpers import (
    print_step, print_subagent, print_report,
    print_evaluation, print_sources_table,
    extract_json, estimate_complexity,
    deduplicate_sources,
)


# ═══════════════════════════════════════════════════════════════════════════════
# 1. STATE — TypedDict with Annotated reducers
# ═══════════════════════════════════════════════════════════════════════════════

def _replace(old: Any, new: Any) -> Any:
    """Reducer: last-write-wins (default for scalar fields)."""
    return new


def _merge_lists(old: list, new: list) -> list:
    """Reducer: append-only for list fields."""
    return (old or []) + (new or [])


class SubagentWorkerInput(TypedDict):
    """State slice sent to each parallel worker via Send()."""
    task_id: str
    task_type: str
    objective: str
    search_queries: list[str]


class SubagentWorkerOutput(TypedDict):
    """What each worker returns — merged into parent state via reducer."""
    task_id: str
    status: str
    raw_response: str
    task_objective: str
    sources: list[dict]


class ResearchState(TypedDict, total=False):
    """
    Typed graph state — the single source of truth flowing through the graph.

    Fields with `Annotated[..., operator.add]` use an *append* reducer:
    every node update is concatenated, not replaced. This is critical for
    collecting results from parallel workers.
    """
    # ── inputs (set once at invocation) ───────────────────────────────────
    query: str

    # ── research brief (generated before planning) ────────────────────────
    research_brief: dict                    # structured brief from RESEARCH_BRIEF_PROMPT

    # ── planning ──────────────────────────────────────────────────────────
    plan: dict                              # the research plan JSON
    pending_tasks: list[dict]               # tasks to dispatch in next fan-out

    # ── results (append-only via reducer) ─────────────────────────────────
    subagent_results: Annotated[list[dict], operator.add]
    all_sources: Annotated[list[dict], operator.add]

    # ── control flow ──────────────────────────────────────────────────────
    loop_count: int
    is_sufficient: bool

    # ── outputs ───────────────────────────────────────────────────────────
    raw_report: str
    final_report: str

    # ── persistence ───────────────────────────────────────────────────────
    memory: AgentMemory


# ═══════════════════════════════════════════════════════════════════════════════
# 2. GRAPH NODES — each receives (state, config) → partial state update
# ═══════════════════════════════════════════════════════════════════════════════

# ── Node 0: write_research_brief ──────────────────────────────────────────────

def write_research_brief(state: ResearchState, config: RunnableConfig) -> dict:
    """
    Generate a structured research brief BEFORE planning.
    The brief scopes the research: core question, sub-questions, entities, and
    suggested agent count. This prevents the planner from over- or under-
    decomposing the work.
    """
    query = state["query"]

    cfg = config.get("configurable", {})
    lead_model = cfg.get("lead_model", LEAD_MODEL)

    print_step(
        "📑 Generating Research Brief",
        f"Scoping the research for: {query[:80]}...",
    )

    llm = get_llm(model=lead_model, temperature=0, max_tokens=2048)

    response = llm.invoke([
        ("system", "Tu es un expert en scoping de recherche. Retourne UNIQUEMENT du JSON valide."),
        ("user", RESEARCH_BRIEF_PROMPT.format(query=query)),
    ])

    brief = extract_json(response.content)

    if not brief:
        brief = {
            "research_topic": query[:100],
            "core_question": query,
            "sub_questions": [query],
            "expected_output": "Rapport structuré",
            "scope": "Général",
            "key_entities": [],
            "parallelizable": True,
            "suggested_agent_count": 3,
        }

    n_sub = len(brief.get("sub_questions", []))
    n_agents = brief.get("suggested_agent_count", 3)
    print_step(
        "Research Brief Ready",
        f"Sub-questions: {n_sub} | Suggested agents: {n_agents}\n"
        f"Topic: {brief.get('research_topic', 'N/A')}",
        style="bold cyan",
    )

    return {"research_brief": brief}


# ── Node 1: plan_research ─────────────────────────────────────────────────────

def plan_research(state: ResearchState, config: RunnableConfig) -> dict:
    """
    Analyse la requête et crée un plan de recherche décomposé.
    Uses the research brief to inform task decomposition.
    """
    query = state["query"]
    brief = state.get("research_brief", {})
    memory: AgentMemory = state["memory"]

    # Configurable overrides via RunnableConfig
    cfg = config.get("configurable", {})
    lead_model = cfg.get("lead_model", LEAD_MODEL)
    max_subs = cfg.get("max_subagents", MAX_SUBAGENTS)

    print_step("📋 Planning Research", f"Query: {query}")

    llm = get_llm(model=lead_model, temperature=0, max_tokens=4096)
    complexity_hint = estimate_complexity(query)

    # Build a brief section for the planning prompt
    brief_section = ""
    if brief:
        import json as _json
        brief_section = f"""
## Research Brief (pré-analyse)
```json
{_json.dumps(brief, indent=2, ensure_ascii=False)}
```
Utilise ce brief pour guider ta décomposition. Le nombre de sous-agents suggéré est {brief.get('suggested_agent_count', 3)}.
Les sous-questions identifiées sont :
{chr(10).join(f'- {q}' for q in brief.get('sub_questions', []))}
"""

    planning_prompt = f"""Analyse cette requête de recherche et crée un plan ULTRA-DÉTAILLÉ pour un rapport de 10+ pages.

## Requête utilisateur
{query}

{brief_section}

## Estimation de complexité (heuristique)
{complexity_hint}

## Instructions CRITIQUES
1. Évalue la complexité (simple, moderate, complex)
2. Décompose en sous-tâches parallélisables — CHAQUE aspect doit avoir un subagent dédié
3. Pour un benchmark télécom, tu DOIS avoir des subagents SÉPARÉS pour :
   - Un subagent pour les offres FIBRE FTTH (prix, débits, conditions de CHAQUE opérateur)
   - Un subagent pour les forfaits POSTPAYÉ / avec engagement (CHAQUE forfait de CHAQUE opérateur)
   - Un subagent pour les offres PRÉPAYÉ (pass data, pass voix, recharges, cartes SIM)
   - Un subagent pour les offres 5G spécifiques et les offres digitales (Yoxo, win by inwi)
   - Un subagent pour les TERMINAUX et smartphones liés aux abonnements
   - Un subagent pour les performances réseau (Speedtest, nPerf, Opensignal, parts de marché)
   - Un subagent pour les innovations et actualités 2025 (data centers, alliances, 5G)
   - Un subagent pour les documents internes Orange Maroc (si pertinent)

4. Calibre le nombre de subagents en utilisant le brief :
   - Simple → 2-3 subagents
   - Modéré → 4-6 subagents
   - Complexe → 7-{max_subs} subagents

5. CHAQUE subagent reçoit :
   - task_id: identifiant unique (ex: "web_fibre", "web_prepaid", "web_postpaid")
   - task_type: "web" ou "document"
   - objective: objectif HYPER-SPÉCIFIQUE (pas "les offres" mais "TOUS les pass prépayés data/voix/mixtes d'inwi avec prix")
   - search_queries: 3-5 requêtes variées et spécifiques
   - tools_to_use: ["tavily_search", "duckduckgo_search", "web_scraper"] pour web
   - boundaries: ce qu'il ne doit PAS chercher

Retourne UNIQUEMENT un JSON valide :
```json
{{
    "query_complexity": "simple|moderate|complex",
    "strategy": "Description de la stratégie",
    "subtasks": [
        {{
            "task_id": "web_fibre",
            "task_type": "web",
            "objective": "Objectif ULTRA-SPÉCIFIQUE et DÉTAILLÉ",
            "search_queries": ["requête 1 claire", "requête 2 variée", "requête 3 angle différent"],
            "output_format": "structured findings with tables",
            "tools_to_use": ["tavily_search", "duckduckgo_search", "web_scraper"],
            "boundaries": "Ne pas chercher X, Y"
        }}
    ],
    "expected_output": "Rapport de benchmark de 10+ pages avec tableaux, notations et comparaisons"
}}
```
"""

    response = llm.invoke([
        ("system", LEAD_RESEARCHER_SYSTEM),
        ("user", planning_prompt),
    ])

    plan_data = extract_json(response.content)

    if not plan_data:
        plan_data = {
            "query_complexity": complexity_hint,
            "strategy": "Recherche web directe",
            "subtasks": [{
                "task_id": "web_1",
                "task_type": "web",
                "objective": query,
                "search_queries": [query[:50]],
                "output_format": "structured findings",
                "tools_to_use": ["duckduckgo_search"],
                "boundaries": "none",
            }],
            "expected_output": "Réponse structurée à la requête",
        }

    # Cap subagents
    subtasks = plan_data.get("subtasks", [])
    if len(subtasks) > max_subs:
        plan_data["subtasks"] = subtasks[:max_subs]

    # Persist to memory (survives context truncation)
    memory.save_plan(plan_data)

    complexity = plan_data.get("query_complexity", complexity_hint)
    n_tasks = len(plan_data.get("subtasks", []))
    print_step(
        "Research Plan Ready",
        f"Complexity: {complexity} | Subagents: {n_tasks}\n"
        f"Strategy: {plan_data.get('strategy', 'N/A')}",
        style="bold yellow",
    )
    for task in plan_data.get("subtasks", []):
        print_subagent(task["task_id"], task["task_type"], task["objective"])

    return {
        "plan": plan_data,
        "pending_tasks": plan_data.get("subtasks", []),
    }


# ── Node 2: execute_single_subagent (target of Send) ────────────────────────

def execute_single_subagent(state: SubagentWorkerInput) -> dict:
    """
    Worker node: runs ONE subagent.
    Invoked in parallel via Send() — each call gets its own input slice.
    Returns data that is merged into parent state via the `operator.add` reducer.
    """
    task_id = state["task_id"]
    task_type = state["task_type"]
    objective = state["objective"]
    queries = state.get("search_queries", [objective[:50]])

    try:
        if task_type == "document":
            result = create_doc_subagent(objective, queries)
        else:
            result = create_web_subagent(objective, queries)

        status_icon = "✅"
        status = "success"
        raw_response = result.get("raw_response", "")
    except Exception as e:
        status_icon = "❌"
        status = "error"
        raw_response = f"Error: {str(e)}"

    print(f"  {status_icon} [{task_id}] completed")

    # Extract sources from the response JSON
    sources: list[dict] = []
    parsed = extract_json(raw_response)
    if parsed and isinstance(parsed, dict):
        sources = parsed.get("sources", [])

    # Return partial state — reducer will append to parent lists
    return {
        "subagent_results": [{
            "task_id": task_id,
            "status": status,
            "raw_response": raw_response,
            "task_objective": objective,
        }],
        "all_sources": sources,
    }


# ── Node 2b: fan_out_subagents (dispatches Send per task) ───────────────────

def fan_out_subagents(state: ResearchState, config: RunnableConfig) -> Command:
    """
    Dispatches parallel subagent workers via Send().
    Each pending task becomes a Send() to the 'run_subagent' worker node.
    After all workers finish, the graph proceeds to 'evaluate_results'.
    """
    pending = state.get("pending_tasks", [])
    loop = state.get("loop_count", 0) + 1
    memory: AgentMemory = state["memory"]
    memory.increment_iteration()

    print_step(
        f"⚡ Dispatching Subagents (Loop {loop})",
        f"Sending {len(pending)} parallel workers...",
    )

    sends = []
    for task in pending:
        sends.append(Send("run_subagent", {
            "task_id": task["task_id"],
            "task_type": task["task_type"],
            "objective": task["objective"],
            "search_queries": task.get("search_queries", [task["objective"][:50]]),
        }))

    return Command(
        update={
            "loop_count": loop,
            "pending_tasks": [],  # clear pending queue
        },
        goto=sends,
    )


# ── Node 3: evaluate_results ────────────────────────────────────────────────

def evaluate_results(state: ResearchState, config: RunnableConfig) -> dict:
    """
    Évalue si les résultats collectés sont suffisants.
    Si non, génère des tâches supplémentaires pour une nouvelle boucle.
    """
    query = state["query"]
    results = state.get("subagent_results", [])
    memory: AgentMemory = state["memory"]
    loop = state.get("loop_count", 1)

    cfg = config.get("configurable", {})
    max_loops = cfg.get("max_research_loops", MAX_RESEARCH_LOOPS)
    lead_model = cfg.get("lead_model", LEAD_MODEL)

    # Force stop on last allowed loop
    if loop >= max_loops:
        print_evaluation(True, 0.7, f"Max loops ({max_loops}) reached → synthesis.", loop)
        return {"is_sufficient": True}

    print_step(f"📊 Evaluating Results (Loop {loop})", "Checking completeness...")

    llm = get_llm(model=lead_model, temperature=0, max_tokens=2048)

    results_summary = ""
    for r in results:
        task_id = r.get("task_id", "?")
        objective = r.get("task_objective", "N/A")
        status = r.get("status", "?")
        preview = str(r.get("raw_response", ""))[:400]
        results_summary += f"\n[{task_id}] ({status}) — {objective}\n{preview}\n---\n"

    eval_prompt = EVALUATION_PROMPT.format(
        original_query=query,
        plan_summary=memory.get_plan_summary(),
        current_results=results_summary,
        loop_number=loop,
        max_loops=max_loops,
    )

    response = llm.invoke([
        ("system", LEAD_RESEARCHER_SYSTEM),
        ("user", eval_prompt),
    ])

    eval_data = extract_json(response.content)

    if not eval_data:
        print_evaluation(True, 0.6, "Could not parse evaluation → proceeding.", loop)
        return {"is_sufficient": True}

    is_sufficient = eval_data.get("is_sufficient", True)
    confidence = eval_data.get("confidence", 0.5)
    reasoning = eval_data.get("reasoning", "N/A")
    additional_tasks = eval_data.get("additional_tasks", [])

    print_evaluation(is_sufficient, confidence, reasoning, loop)

    if not is_sufficient and additional_tasks:
        return {
            "is_sufficient": False,
            "pending_tasks": additional_tasks[:3],
        }

    return {"is_sufficient": True}


# ── Node 4: synthesize_results ───────────────────────────────────────────────

def synthesize_results(state: ResearchState, config: RunnableConfig) -> dict:
    """
    Lead agent synthétise tous les résultats en un rapport cohérent.
    Uses multi-part synthesis to overcome DeepSeek's ~8K output token limit.
    Part 1: Executive summary + Fibre + Postpaid + Prepaid
    Part 2: 5G + Digital + Terminals + Network + Innovations
    Part 3: Ratings table + SWOT + Gaps + Conclusions
    """
    query = state["query"]
    results = state.get("subagent_results", [])

    cfg = config.get("configurable", {})
    lead_model = cfg.get("lead_model", LEAD_MODEL)

    print_step("📝 Synthesizing Results", f"Combining {len(results)} subagent reports in 3 parts...")

    llm = get_llm(model=lead_model, temperature=0, max_tokens=8192)

    # Build the subagent results text (shared across all parts)
    results_text = ""
    for r in results:
        task_id = r.get("task_id", "unknown")
        objective = r.get("task_objective", "N/A")
        response = r.get("raw_response", "No response")
        status = r.get("status", "unknown")
        results_text += (
            f"\n### Subagent [{task_id}] — Status: {status}\n"
            f"**Objective:** {objective}\n"
            f"**Findings:**\n{response}\n"
            f"{'─' * 60}\n"
        )

    # Helper to strip markdown code fences from LLM output
    def clean_llm_output(raw: str) -> str:
        raw = raw.strip()
        if raw.startswith("```"):
            lines = raw.split("\n")
            if lines[0].startswith("```"):
                lines = lines[1:]
            if lines and lines[-1].strip() == "```":
                lines = lines[:-1]
            raw = "\n".join(lines)
        return raw.strip()

    # ── Part 1: Executive summary + Fibre + Postpaid + Prepaid ──────────
    print_step("📝 Synthesis Part 1/3", "Executive summary + Fibre + Postpayé + Prépayé...")
    prompt_p1 = SYNTHESIS_PROMPT_PART1.format(
        subagent_results=results_text,
    )
    resp1 = llm.invoke([
        ("system", LEAD_RESEARCHER_SYSTEM),
        ("user", prompt_p1),
    ])
    part1 = clean_llm_output(resp1.content)

    # ── Part 2: 5G + Digital + Terminals + Network + Innovations ────────
    print_step("📝 Synthesis Part 2/3", "5G + Digital + Terminaux + Réseau + Innovations...")
    prompt_p2 = SYNTHESIS_PROMPT_PART2.format(
        subagent_results=results_text,
    )
    resp2 = llm.invoke([
        ("system", LEAD_RESEARCHER_SYSTEM),
        ("user", prompt_p2),
    ])
    part2 = clean_llm_output(resp2.content)

    # ── Part 3: Ratings + SWOT + Gaps + Conclusions ─────────────────────
    print_step("📝 Synthesis Part 3/3", "Notations ★ + SWOT + Conclusions + Recommandations...")
    prompt_p3 = SYNTHESIS_PROMPT_PART3.format(
        subagent_results=results_text,
        original_query=query,
    )
    resp3 = llm.invoke([
        ("system", LEAD_RESEARCHER_SYSTEM),
        ("user", prompt_p3),
    ])
    part3 = clean_llm_output(resp3.content)

    # ── Combine all parts ───────────────────────────────────────────────
    full_report = part1 + "\n\n" + part2 + "\n\n" + part3

    # Safety: if any part returned JSON instead of Markdown, try to extract
    if full_report.startswith("{") or full_report.startswith("["):
        import json as _json
        try:
            data = _json.loads(full_report)
            if isinstance(data, dict):
                for key in ["report", "report_content", "content", "markdown"]:
                    if key in data and isinstance(data[key], str):
                        full_report = data[key]
                        break
        except _json.JSONDecodeError:
            pass

    return {"raw_report": full_report}


# ── Node 5: add_citations_node ──────────────────────────────────────────────

def add_citations_node(state: ResearchState, config: RunnableConfig) -> dict:
    """
    Citation agent ajoute les références sources au rapport.
    """
    raw_report = state.get("raw_report", "")
    all_sources = deduplicate_sources(state.get("all_sources", []))
    memory: AgentMemory = state["memory"]

    n_sources = len(all_sources)
    print_step("📌 Adding Citations", f"Processing {n_sources} sources...")

    if n_sources > 0:
        print_sources_table(all_sources)

    # Save sources to memory
    memory.add_sources(all_sources)

    final_report = add_citations(raw_report, all_sources)
    memory.save_final_report(final_report)

    return {"final_report": final_report}


# ═══════════════════════════════════════════════════════════════════════════════
# 3. ROUTING FUNCTIONS — conditional edges
# ═══════════════════════════════════════════════════════════════════════════════

def should_continue_research(
    state: ResearchState,
) -> Literal["synthesize_results", "fan_out_subagents"]:
    """
    Conditional edge after evaluate_results:
      • sufficient   → synthesize_results
      • need more    → fan_out_subagents (loop back)
    """
    if state.get("is_sufficient", False):
        return "synthesize_results"
    return "fan_out_subagents"


# ═══════════════════════════════════════════════════════════════════════════════
# 4. BUILD THE GRAPH — compile into a runnable
# ═══════════════════════════════════════════════════════════════════════════════

def build_research_graph():
    """
    Construct and compile the LangGraph StateGraph.

    Graph topology:

        START
          │
          ▼
      write_research_brief
          │
          ▼
      plan_research
          │
          ▼
      fan_out_subagents ──Send()──▶ run_subagent (×N parallel)
          │                              │
          │         ◄── reducer merges ──┘
          ▼
      evaluate_results
          │
          ├── (sufficient) ──▶ synthesize_results ──▶ add_citations ──▶ END
          │
          └── (need more) ──▶ fan_out_subagents  (loop)
    """
    graph = StateGraph(ResearchState)

    # ── Register nodes ────────────────────────────────────────────────────
    graph.add_node("write_research_brief", write_research_brief)
    graph.add_node("plan_research", plan_research)
    graph.add_node("fan_out_subagents", fan_out_subagents,
                   destinations=("run_subagent",))
    graph.add_node("run_subagent", execute_single_subagent)
    graph.add_node("evaluate_results", evaluate_results)
    graph.add_node("synthesize_results", synthesize_results)
    graph.add_node("add_citations", add_citations_node)

    # ── Edges ─────────────────────────────────────────────────────────────
    graph.add_edge(START, "write_research_brief")
    graph.add_edge("write_research_brief", "plan_research")
    graph.add_edge("plan_research", "fan_out_subagents")

    # Workers feed into evaluation
    graph.add_edge("run_subagent", "evaluate_results")

    # Conditional: loop or synthesize
    graph.add_conditional_edges(
        "evaluate_results",
        should_continue_research,
        {
            "synthesize_results": "synthesize_results",
            "fan_out_subagents": "fan_out_subagents",
        },
    )

    graph.add_edge("synthesize_results", "add_citations")
    graph.add_edge("add_citations", END)

    return graph.compile()


# ═══════════════════════════════════════════════════════════════════════════════
# 5. PUBLIC API — run_research()
# ═══════════════════════════════════════════════════════════════════════════════

def run_research(
    query: str,
    *,
    lead_model: str | None = None,
    max_subagents: int | None = None,
    max_loops: int | None = None,
) -> str:
    """
    Main entry point: run a deep research query.

    Args:
        query:         The user's research question.
        lead_model:    Override the lead LLM model name.
        max_subagents: Override max subagents per loop.
        max_loops:     Override max research iterations.

    Returns:
        The final research report with citations (Markdown string).
    """
    graph = build_research_graph()

    # ── Initial state ─────────────────────────────────────────────────────
    initial_state: ResearchState = {
        "query": query,
        "research_brief": {},
        "plan": {},
        "pending_tasks": [],
        "subagent_results": [],
        "all_sources": [],
        "loop_count": 0,
        "is_sufficient": False,
        "raw_report": "",
        "final_report": "",
        "memory": AgentMemory(),
    }

    # ── RunnableConfig with overrides ─────────────────────────────────────
    run_config: RunnableConfig = {
        "configurable": {
            "lead_model": lead_model or LEAD_MODEL,
            "max_subagents": max_subagents or MAX_SUBAGENTS,
            "max_research_loops": max_loops or MAX_RESEARCH_LOOPS,
        },
        "recursion_limit": 100,
    }

    model_name = lead_model or LEAD_MODEL
    max_l = max_loops or MAX_RESEARCH_LOOPS

    print_step(
        "🚀 Deep Research Agent",
        f"Starting research...\n\n"
        f"Query: {query}\n"
        f"Model: {model_name} (DeepSeek)\n"
        f"Search: Tavily (premium) + DuckDuckGo (free)\n"
        f"Max loops: {max_l}\n"
        f"Mode: ULTRA-DETAILED (10+ pages, star ratings ★)\n"
        f"Architecture: Think→Search→Compress + Research Brief",
        style="bold magenta",
    )

    try:
        result = graph.invoke(initial_state, config=run_config)
        final_report = result.get("final_report", "No report generated.")
        print_report(final_report)
        return final_report

    except Exception as e:
        error_msg = (
            f"# ❌ Research Error\n\n"
            f"An error occurred during research:\n```\n{str(e)}\n```"
        )
        print_step("Error", str(e), style="bold red")
        return error_msg
