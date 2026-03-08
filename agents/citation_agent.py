"""
Citation Agent — post-processes the research report to add proper citations.
Ensures all factual claims are attributed to their sources.
"""

from __future__ import annotations

from config import get_llm, LEAD_MODEL, CITATION_AGENT_SYSTEM


def add_citations(report: str, sources: list[dict]) -> str:
    """
    Process the research report and add inline citations.

    Args:
        report: The synthesized research report.
        sources: List of all sources used by subagents.

    Returns:
        The report with inline citations [1], [2], etc. and a Sources section.
    """
    if not sources:
        return report + "\n\n---\n\n## Sources\n*Aucune source externe citée.*"

    llm = get_llm(
        model=LEAD_MODEL,
        temperature=0,
        max_tokens=16384,
    )

    # Format sources for the citation agent
    sources_text = ""
    for i, src in enumerate(sources, 1):
        title = src.get("title", src.get("document", "Unknown"))
        url = src.get("url", src.get("page", "N/A"))
        snippet = src.get("snippet", src.get("content", ""))[:300]
        sources_text += f"[{i}] {title}\n    URL/Page: {url}\n    Extrait: {snippet}\n\n"

    prompt = f"""Voici un rapport de recherche en Markdown et les sources utilisées.
Ajoute des citations [1], [2], etc. aux affirmations factuelles du rapport quand une source correspond.

## RÈGLES CRITIQUES
1. Tu reçois du Markdown → tu retournes du Markdown UNIQUEMENT. JAMAIS de JSON.
2. Commence directement par le premier caractère du rapport (le # du titre).
3. NE SUPPRIME aucun contenu — ajoute UNIQUEMENT les citations [N].
4. Préserve EXACTEMENT la structure (titres ##, tableaux, listes -, etc.)
5. Une affirmation peut avoir plusieurs citations [1][3].
6. Si une info n'a PAS de source correspondante → NE METS RIEN. Pas de tag, pas de marqueur. Laisse le texte tel quel.
7. N'ajoute JAMAIS [non sourcé] ou [sans source] ou tout autre marqueur d'absence de source.
8. Termine par une section "## Sources" avec la liste numérotée.

## Rapport à annoter
{report}

## Sources disponibles ({len(sources)} sources)
{sources_text}

Retourne UNIQUEMENT le rapport Markdown complet avec citations. Commence par # directement.
"""

    try:
        response = llm.invoke([
            ("system", CITATION_AGENT_SYSTEM),
            ("user", prompt),
        ])
        cited_report = response.content

        # Clean up: if LLM wrapped in ```markdown or ```, strip it
        if cited_report.startswith("```"):
            lines = cited_report.split("\n")
            # Remove first line (```markdown or ```) and last line (```)
            if lines[0].startswith("```"):
                lines = lines[1:]
            if lines and lines[-1].strip() == "```":
                lines = lines[:-1]
            cited_report = "\n".join(lines)

        # If the LLM returned JSON instead of Markdown, try to extract
        cited_report = cited_report.strip()
        if cited_report.startswith("{") or cited_report.startswith("["):
            # LLM returned JSON — use the raw report with basic sources
            import json
            try:
                data = json.loads(cited_report)
                if isinstance(data, dict):
                    # Try to extract content from known keys
                    for key in ["report", "report_content", "content", "markdown"]:
                        if key in data and isinstance(data[key], str):
                            cited_report = data[key]
                            break
                    else:
                        # Can't extract — fallback to original
                        cited_report = report
            except json.JSONDecodeError:
                cited_report = report

        return cited_report
    except Exception as e:
        # Fallback: append sources section without inline citations
        sources_section = "\n\n---\n\n## Sources\n"
        for i, src in enumerate(sources, 1):
            title = src.get("title", src.get("document", "Unknown"))
            url = src.get("url", src.get("page", "N/A"))
            sources_section += f"[{i}] {title} — {url}\n"
        return report + sources_section
