"""
Agent memory store — persists plans, intermediate results, and context
so agents survive context truncation during long research sessions.

Inspired by Anthropic's approach: agents save their plan to memory so it
survives if the context window is truncated.
"""

from __future__ import annotations

import json
from datetime import datetime
from typing import Any


class AgentMemory:
    """
    Structured memory store for the research agent system.

    Persists:
    - Research plan (critical — survives context limits)
    - Subagent results (indexed by task_id)
    - Iteration history (tracks research loops)
    - Final report
    """

    def __init__(self):
        self._store: dict[str, Any] = {}
        self._history: list[dict] = []
        self._iteration: int = 0

    # ─── Generic key-value ───────────────────────────────────────────────

    def save(self, key: str, value: Any) -> None:
        """Save a value to memory."""
        self._store[key] = value
        self._history.append({
            "action": "save",
            "key": key,
            "timestamp": datetime.now().isoformat(),
        })

    def get(self, key: str, default: Any = None) -> Any:
        """Retrieve a value from memory."""
        return self._store.get(key, default)

    # ─── Research plan ───────────────────────────────────────────────────

    def save_plan(self, plan: dict) -> None:
        """Save the research plan (critical for context survival)."""
        self.save("research_plan", plan)

    def get_plan(self) -> dict | None:
        return self.get("research_plan")

    def get_plan_summary(self) -> str:
        """Get a compact string summary of the plan."""
        plan = self.get_plan()
        if not plan:
            return "No plan saved."
        try:
            complexity = plan.get("query_complexity", "unknown")
            strategy = plan.get("strategy", "N/A")
            n_tasks = len(plan.get("subtasks", []))
            tasks_summary = "\n".join(
                f"  - [{t['task_id']}] ({t['task_type']}) {t['objective']}"
                for t in plan.get("subtasks", [])
            )
            return (
                f"Complexity: {complexity}\n"
                f"Strategy: {strategy}\n"
                f"Tasks ({n_tasks}):\n{tasks_summary}"
            )
        except Exception:
            return json.dumps(plan, ensure_ascii=False)[:500]

    # ─── Subagent results ────────────────────────────────────────────────

    def save_subagent_result(self, task_id: str, result: dict) -> None:
        """Save a subagent's result."""
        results = self.get("subagent_results", {})
        results[task_id] = {
            **result,
            "saved_at": datetime.now().isoformat(),
            "iteration": self._iteration,
        }
        self.save("subagent_results", results)

    def get_subagent_result(self, task_id: str) -> dict | None:
        """Get a specific subagent result."""
        results = self.get("subagent_results", {})
        return results.get(task_id)

    def get_all_results(self) -> dict:
        """Get all subagent results."""
        return self.get("subagent_results", {})

    def get_results_summary(self) -> str:
        """Get a compact summary of all results collected so far."""
        results = self.get_all_results()
        if not results:
            return "No results collected yet."

        parts = []
        for task_id, r in results.items():
            status = r.get("status", "unknown")
            objective = r.get("task_objective", "N/A")
            response_preview = str(r.get("raw_response", ""))[:200]
            parts.append(
                f"[{task_id}] status={status} | obj={objective}\n"
                f"  Preview: {response_preview}..."
            )
        return "\n".join(parts)

    # ─── Iteration tracking ──────────────────────────────────────────────

    def increment_iteration(self) -> int:
        """Increment and return the current iteration number."""
        self._iteration += 1
        self.save("current_iteration", self._iteration)
        return self._iteration

    @property
    def iteration(self) -> int:
        return self._iteration

    # ─── Sources ─────────────────────────────────────────────────────────

    def add_sources(self, sources: list[dict]) -> None:
        """Add sources to the global sources list."""
        existing = self.get("all_sources", [])
        existing.extend(sources)
        # Deduplicate by URL
        seen = set()
        unique = []
        for s in existing:
            key = s.get("url", s.get("document", str(s)))
            if key not in seen:
                seen.add(key)
                unique.append(s)
        self.save("all_sources", unique)

    def get_all_sources(self) -> list[dict]:
        return self.get("all_sources", [])

    # ─── Final report ────────────────────────────────────────────────────

    def save_final_report(self, report: str) -> None:
        self.save("final_report", report)

    def get_final_report(self) -> str | None:
        return self.get("final_report")

    # ─── Debugging ───────────────────────────────────────────────────────

    def dump(self) -> str:
        """Dump full memory as JSON string (for debugging)."""
        return json.dumps(self._store, indent=2, ensure_ascii=False, default=str)

    def __repr__(self) -> str:
        n_results = len(self.get_all_results())
        n_sources = len(self.get_all_sources())
        return (
            f"AgentMemory(iteration={self._iteration}, "
            f"results={n_results}, sources={n_sources})"
        )
