# 🔬 Deep Research Agent — Orange Maroc

Multi-agent deep research system inspired by [Anthropic's multi-agent research architecture](https://www.anthropic.com/engineering/multi-agent-research-system).

Built with **LangChain + LangGraph** — uses **DeepSeek** models (OpenAI-compatible, very affordable) and **DuckDuckGo** (100% free, no API key) to perform complex research across **web** and **internal documents** simultaneously.

## Architecture

```
User Query
    │
    ▼
┌───────────────────────────────────────────────────────────────────┐
│  LangGraph StateGraph (TypedDict state + Annotated reducers)      │
│                                                                   │
│  ┌─────────────────────┐                                         │
│  │   plan_research      │  DeepSeek LLM — orchestrator            │
│  │   (analyse + plan)   │  RunnableConfig for model overrides     │
│  └────────┬────────────┘                                         │
│           │                                                       │
│           ▼                                                       │
│  ┌─────────────────────┐                                         │
│  │ fan_out_subagents    │  Uses Send() for dynamic fan-out        │
│  │ (Command + Send)     │  Uses Command() for routing             │
│  └────────┬────────────┘                                         │
│      Send │ × N parallel workers                                  │
│    ┌──────┼──────┬──────────┐                                    │
│    ▼      ▼      ▼          ▼                                    │
│  ┌────┐ ┌────┐ ┌────┐ ┌────────┐                                │
│  │Web │ │Web │ │Doc │ │Doc     │  run_subagent (parallel)        │
│  │ #1 │ │ #2 │ │ #1 │ │ #2     │  Annotated[list, operator.add]  │
│  └──┬─┘ └──┬─┘ └──┬─┘ └──┬─────┘  merges results via reducer    │
│     │      │      │      │                                       │
│   DDG    DDG   FAISS   FAISS                                     │
│  Search  Search  RAG    RAG                                      │
│     │      │      │      │                                       │
│     └──────┴──────┴──────┘                                       │
│           │ reducer merge                                         │
│           ▼                                                       │
│  ┌─────────────────────┐                                         │
│  │  evaluate_results    │  Confidence scoring                     │
│  │  (loop or proceed)   │  Conditional edge                      │
│  └────────┬────────────┘                                         │
│      ┌────┴─────┐                                                │
│      │ need     │ sufficient                                      │
│      │ more     │                                                 │
│      ▼          ▼                                                 │
│   (loop back)  ┌─────────────────────┐                           │
│   fan_out ◄──  │  synthesize_results  │  Full report generation   │
│                └────────┬────────────┘                           │
│                         ▼                                         │
│                ┌─────────────────────┐                           │
│                │  add_citations       │  Source attribution        │
│                └────────┬────────────┘                           │
│                         ▼                                         │
│                        END                                        │
└───────────────────────────────────────────────────────────────────┘
```

## Modern LangGraph Patterns Used

| Pattern | Where | Why |
|---------|-------|-----|
| `TypedDict` state | `ResearchState` | Type-safe state schema with IDE autocompletion |
| `Annotated[list, operator.add]` | `subagent_results`, `all_sources` | Append-only reducer: parallel workers merge without overwriting |
| `RunnableConfig` | All node functions | Configurable model overrides, loop limits at invocation time |
| `Send("node", state)` | `fan_out_subagents` | Dynamic fan-out: spawn N workers at runtime (map-reduce) |
| `Command(update, goto)` | `fan_out_subagents` | Update state + route to Send targets in one atomic operation |
| `add_conditional_edges` | `evaluate_results` | Route to "synthesize" or "loop back" based on evaluation |
| `StateGraph(TypedDict)` | `build_research_graph()` | Compiled, type-checked graph with proper validation |

## Key Features

- 🧠 **DeepSeek models** — OpenAI-compatible, very affordable (lead agent + subagents)
- 🔍 **DuckDuckGo search** — 100% free, no API key required
- ⚡ **Parallel subagents** — Dynamic fan-out via `Send()` API (map-reduce pattern)
- 🔄 **Iterative evaluation loop** — Re-researches if results are insufficient
- 📄 **Document RAG** — FAISS vector store with PDF/DOCX/TXT/CSV/PPTX support
- 📌 **Citation agent** — All claims attributed to numbered sources [1], [2]
- 🧩 **RunnableConfig** — Override model, max loops, max subagents per invocation
- 💾 **Agent memory** — Plan and results persist across iterations

## Setup

```bash
# 1. Create virtual environment
python -m venv venv
source venv/bin/activate  # Linux/Mac
# venv\Scripts\activate   # Windows

# 2. Install dependencies
pip install -r requirements.txt

# 3. Configure your DeepSeek API key
cp .env.example .env
# Edit .env → set DEEPSEEK_API_KEY=sk-xxxxxxxx

# 4. (Optional) Index your internal documents
python -m tools.document_indexer --docs-dir ./documents

# 5. Run a research query
python main.py "Quelles sont les tendances IA dans le secteur télécom en 2025?"
```

## Environment Variables

| Variable | Required | Default | Description |
|----------|----------|---------|-------------|
| `DEEPSEEK_API_KEY` | **Yes** | — | DeepSeek API key ([platform.deepseek.com](https://platform.deepseek.com)) |
| `DEEPSEEK_BASE_URL` | No | `https://api.deepseek.com` | API endpoint |
| `LEAD_MODEL` | No | `deepseek-chat` | Lead orchestrator model |
| `SUBAGENT_MODEL` | No | `deepseek-chat` | Subagent worker model |
| `MAX_SUBAGENTS` | No | `8` | Max subagents per research loop |
| `MAX_RESEARCH_LOOPS` | No | `3` | Max iterative loops |
| `DOCS_DIR` | No | `./documents` | Path to documents folder |

## Usage Examples

```bash
# Simple factual query (1 subagent)
python main.py "Quel est le revenu d'Orange Maroc en 2024?"

# Comparative research (3-4 subagents)
python main.py "Compare les stratégies IA d'Orange, Maroc Telecom et Inwi"

# Deep research with internal docs (5+ subagents)
python main.py "Analyse les opportunités d'automatisation IA pour le service client Orange Maroc en se basant sur nos documents internes et les benchmarks du marché"

# Interactive mode
python main.py --interactive

# With RunnableConfig overrides (in Python)
from agents import run_research
report = run_research(
    "Ma requête complexe",
    lead_model="deepseek-reasoner",  # Use R1 for lead
    max_subagents=6,
    max_loops=2,
)
```

## Project Structure

```
files/
├── main.py                    # CLI entry point (auto-saves reports)
├── config.py                  # Configuration, API keys, prompts
├── agents/
│   ├── lead_researcher.py     # 🧠 LangGraph orchestrator (TypedDict + Send + Command)
│   ├── web_subagent.py        # 🌐 Web research (DuckDuckGo + scraper)
│   ├── doc_subagent.py        # 📄 Document research (FAISS RAG)
│   └── citation_agent.py      # 📌 Citation post-processor
├── tools/
│   ├── web_search.py          # DuckDuckGo search + news tools
│   ├── web_scraper.py         # Web page content extractor
│   ├── document_retriever.py  # FAISS vector retrieval tool
│   └── document_indexer.py    # PDF/DOCX/TXT → FAISS indexing
├── utils/
│   ├── memory.py              # Agent memory store
│   └── helpers.py             # Rich console output, JSON extraction
├── documents/                 # Your documents (PDF, DOCX, TXT, CSV, PPTX)
├── vectorstore/               # FAISS index (auto-generated)
├── reports/                   # Auto-saved research reports
├── requirements.txt
├── .env.example
└── README.md
```

## Inspired By

- [Anthropic: How we built our multi-agent research system](https://www.anthropic.com/engineering/multi-agent-research-system)
- Key principles applied:
  - **Orchestrator-worker pattern** with parallel subagents
  - **Effort scaling** based on query complexity
  - **Start wide, then narrow** search strategy
  - **Iterative evaluation loop** — re-researches until sufficient
  - **End-state evaluation** over step-by-step validation
