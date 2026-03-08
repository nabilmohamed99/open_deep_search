"""
Shared utilities for the Deep Research Agent.
Console output, JSON extraction, complexity estimation, etc.
"""

from __future__ import annotations

import json
import re
from rich.console import Console
from rich.panel import Panel
from rich.markdown import Markdown
from rich.table import Table

console = Console()


# ─── Console Output ──────────────────────────────────────────────────────────

def print_step(title: str, content: str = "", style: str = "bold cyan"):
    """Print a formatted step in the research process."""
    console.print(Panel(content, title=f"🔬 {title}", border_style=style))


def print_subagent(task_id: str, task_type: str, objective: str):
    """Print subagent spawn info."""
    icon = "🌐" if task_type == "web" else "📄"
    console.print(f"  {icon} [{task_id}] {objective[:120]}", style="dim")


def print_report(report: str):
    """Print the final research report with rich formatting."""
    console.print()
    console.print(Panel(
        Markdown(report),
        title="📋 Research Report",
        border_style="green",
        padding=(1, 2),
    ))


def print_evaluation(is_sufficient: bool, confidence: float, reasoning: str, loop: int):
    """Print evaluation result."""
    icon = "✅" if is_sufficient else "🔄"
    color = "green" if is_sufficient else "yellow"
    console.print(Panel(
        f"Sufficient: {icon} {'Yes' if is_sufficient else 'No — launching additional research'}\n"
        f"Confidence: {confidence:.0%}\n"
        f"Reasoning: {reasoning}",
        title=f"📊 Evaluation (Loop {loop})",
        border_style=color,
    ))


def print_sources_table(sources: list[dict]):
    """Print sources as a rich table."""
    if not sources:
        return
    table = Table(title="📚 Sources Collected", show_lines=True)
    table.add_column("#", style="dim", width=4)
    table.add_column("Title/Document", style="cyan", max_width=40)
    table.add_column("URL/Page", style="blue", max_width=50)

    for i, src in enumerate(sources[:20], 1):  # cap at 20 for display
        title = src.get("title", src.get("document", "Unknown"))[:40]
        url = src.get("url", src.get("page", "N/A"))[:50]
        table.add_row(str(i), title, url)

    console.print(table)


# ─── JSON Extraction ─────────────────────────────────────────────────────────

def extract_json(text: str) -> dict | list | None:
    """
    Extract JSON from LLM response.
    Handles: direct JSON, markdown fences, embedded JSON in text.
    """
    if not text:
        return None

    # Try direct parse first
    try:
        return json.loads(text)
    except (json.JSONDecodeError, TypeError):
        pass

    # Try extracting from markdown code blocks
    patterns = [
        r"```json\s*([\s\S]*?)\s*```",
        r"```\s*([\s\S]*?)\s*```",
    ]
    for pattern in patterns:
        match = re.search(pattern, text, re.DOTALL)
        if match:
            try:
                return json.loads(match.group(1).strip())
            except (json.JSONDecodeError, IndexError):
                continue

    # Try finding a JSON object in the text
    # Find the outermost { ... } or [ ... ]
    for start_char, end_char in [('{', '}'), ('[', ']')]:
        start_idx = text.find(start_char)
        if start_idx == -1:
            continue

        # Find matching end bracket
        depth = 0
        for i in range(start_idx, len(text)):
            if text[i] == start_char:
                depth += 1
            elif text[i] == end_char:
                depth -= 1
                if depth == 0:
                    try:
                        return json.loads(text[start_idx:i + 1])
                    except json.JSONDecodeError:
                        break

    return None


# ─── Complexity Estimation ───────────────────────────────────────────────────

def estimate_complexity(query: str) -> str:
    """
    Heuristic to estimate query complexity.
    Used as a hint for the LLM and as a fallback if classification fails.
    """
    query_lower = query.lower()

    complex_keywords = [
        "compare", "comparer", "analyse", "analyser", "stratégie", "benchmark",
        "roadmap", "approfondi", "détaillé", "exhaustif", "tous les", "complet",
        "impact", "tendances", "opportunités", "recommandations", "évaluer",
        "pros and cons", "advantages", "disadvantages", "comprehensive",
        "in-depth", "research", "investigate", "all", "every", "trend",
    ]
    moderate_keywords = [
        "différence", "avantages", "inconvénients", "comment", "how",
        "pourquoi", "why", "expliquer", "explain", "résumer", "summarize",
        "what are", "quels sont", "list", "lister",
    ]

    complex_count = sum(1 for kw in complex_keywords if kw in query_lower)
    moderate_count = sum(1 for kw in moderate_keywords if kw in query_lower)
    word_count = len(query.split())

    if complex_count >= 2 or word_count > 30:
        return "complex"
    elif moderate_count >= 1 or complex_count >= 1 or word_count > 15:
        return "moderate"
    return "simple"


# ─── Source Formatting ───────────────────────────────────────────────────────

def format_sources(sources: list[dict]) -> str:
    """Format sources list for display or inclusion in text."""
    if not sources:
        return "Aucune source"
    lines = []
    for i, src in enumerate(sources, 1):
        url = src.get("url", src.get("document", "N/A"))
        title = src.get("title", "Sans titre")
        lines.append(f"[{i}] {title} — {url}")
    return "\n".join(lines)


def deduplicate_sources(sources: list[dict]) -> list[dict]:
    """Remove duplicate sources based on URL."""
    seen = set()
    unique = []
    for s in sources:
        key = s.get("url", s.get("document", json.dumps(s, sort_keys=True)))
        if key not in seen:
            seen.add(key)
            unique.append(s)
    return unique
