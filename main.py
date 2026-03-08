#!/usr/bin/env python3
"""
Deep Research Agent — Orange Maroc
Multi-agent deep research system using LangChain + LangGraph.
Powered by DeepSeek (OpenAI-compatible) + DuckDuckGo (free search).

Usage:
    python main.py "Your research query here"
    python main.py --interactive
    python main.py --index-docs  # Index documents first
    python main.py --index-docs --docs-dir ./my_documents
"""

import sys
import argparse
import os
from datetime import datetime

from rich.console import Console
from rich.panel import Panel
from rich.text import Text

console = Console()

BANNER = """
╔══════════════════════════════════════════════════════════════╗
║          🔬  Deep Research Agent — Orange Maroc  🔬          ║
║                                                              ║
║   Multi-agent system • DeepSeek AI • DuckDuckGo Search      ║
║   Web + Documents • Parallel subagents • Iterative loop     ║
╚══════════════════════════════════════════════════════════════╝
"""


def main():
    parser = argparse.ArgumentParser(
        description="Deep Research Agent — Multi-agent research with LangChain + LangGraph + DeepSeek"
    )
    parser.add_argument(
        "query",
        nargs="?",
        default=None,
        help="Research query to investigate",
    )
    parser.add_argument(
        "--interactive", "-i",
        action="store_true",
        help="Interactive mode — ask multiple queries",
    )
    parser.add_argument(
        "--index-docs",
        action="store_true",
        help="Index documents before running",
    )
    parser.add_argument(
        "--docs-dir",
        default=None,
        help="Documents directory (overrides .env)",
    )
    parser.add_argument(
        "--output", "-o",
        default=None,
        help="Save report to a markdown file",
    )
    parser.add_argument(
        "--model", "-m",
        default=None,
        help="Override lead model (e.g., deepseek-reasoner for R1)",
    )
    parser.add_argument(
        "--max-loops",
        type=int,
        default=None,
        help="Override max research loops (default: 3)",
    )
    parser.add_argument(
        "--max-subagents",
        type=int,
        default=None,
        help="Override max subagents per loop (default: 8)",
    )

    args = parser.parse_args()

    console.print(BANNER, style="bold magenta")

    # ─── Index documents if requested ────────────────────────────────────
    if args.index_docs:
        from tools.document_indexer import build_vectorstore
        from config import DOCS_DIR
        docs_dir = args.docs_dir or DOCS_DIR
        build_vectorstore(docs_dir=docs_dir)
        if not args.query and not args.interactive:
            console.print("[green]✅ Document indexing complete.[/green]")
            return

    # ─── Validate API key ────────────────────────────────────────────────
    from config import DEEPSEEK_API_KEY

    if not DEEPSEEK_API_KEY:
        console.print(Panel(
            "[red]❌ DEEPSEEK_API_KEY not set![/red]\n\n"
            "Add it to your .env file:\n"
            "  DEEPSEEK_API_KEY=sk-your-key-here\n\n"
            "Get your key at: https://platform.deepseek.com/api_keys",
            title="Missing API Key",
            border_style="red",
        ))
        sys.exit(1)

    from agents import run_research

    # ─── Interactive mode ────────────────────────────────────────────────
    if args.interactive:
        console.print(Panel(
            "Deep Research Agent — Interactive Mode\n\n"
            "Commands:\n"
            "  • Type your research query and press Enter\n"
            "  • 'index'  → Re-index documents\n"
            "  • 'quit'   → Exit",
            title="🔬 Deep Research — Interactive",
            border_style="magenta",
        ))

        while True:
            try:
                query = console.input("\n[bold cyan]🔍 Query:[/bold cyan] ").strip()

                if not query:
                    continue
                if query.lower() in ("quit", "exit", "q"):
                    console.print("[dim]👋 Goodbye![/dim]")
                    break
                if query.lower() == "index":
                    from tools.document_indexer import build_vectorstore
                    from config import DOCS_DIR
                    build_vectorstore(docs_dir=args.docs_dir or DOCS_DIR)
                    continue

                report = run_research(
                    query,
                    lead_model=args.model,
                    max_subagents=args.max_subagents,
                    max_loops=args.max_loops,
                )

                # Auto-save in interactive mode
                output_path = args.output or _auto_output_path(query)
                _save_report(report, output_path)

            except KeyboardInterrupt:
                console.print("\n[dim]⏹️ Interrupted. Goodbye![/dim]")
                break

    # ─── Single query mode ───────────────────────────────────────────────
    elif args.query:
        report = run_research(
            args.query,
            lead_model=args.model,
            max_subagents=args.max_subagents,
            max_loops=args.max_loops,
        )

        output_path = args.output or _auto_output_path(args.query)
        _save_report(report, output_path)

    else:
        parser.print_help()
        console.print("\n[dim]Examples:[/dim]")
        console.print('  python main.py "Quelles sont les tendances IA dans le télécom en 2025?"')
        console.print('  python main.py --interactive')
        console.print('  python main.py --index-docs --docs-dir ./documents')


def _auto_output_path(query: str) -> str:
    """Generate an automatic output filename based on query and timestamp."""
    os.makedirs("reports", exist_ok=True)
    timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
    # Clean query for filename
    clean = "".join(c if c.isalnum() or c == " " else "" for c in query[:50]).strip()
    clean = clean.replace(" ", "_")[:40]
    return f"reports/{timestamp}_{clean}.md"


def _save_report(report: str, filepath: str):
    """Save report to a markdown file."""
    os.makedirs(os.path.dirname(filepath) or ".", exist_ok=True)
    with open(filepath, "w", encoding="utf-8") as f:
        f.write(report)
    console.print(f"\n[green]📄 Report saved to: {filepath}[/green]")


if __name__ == "__main__":
    main()
