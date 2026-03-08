"""
Think Tool — allows the agent to reason between search calls.

Inspired by Anthropic's think_tool pattern. The agent uses this tool
to analyze results, plan next steps, and decide when to stop.
This prevents the "spin-out" problem where agents search indefinitely.
"""

from __future__ import annotations

from langchain_core.tools import tool


@tool
def think(thought: str) -> str:
    """
    Use this tool to THINK and REASON between search calls.

    Call this tool AFTER each search to analyze what you found and decide
    your next action. This is critical for efficient research.

    Use it to:
    - Analyze: What key information did I just find?
    - Assess gaps: What's still missing?
    - Plan: Should I search more or provide my answer?
    - Budget: How many search calls have I used vs my budget?

    Args:
        thought: Your reasoning about current progress and next steps.

    Returns:
        Your thought (echoed back for context continuity).
    """
    # The tool simply echoes back — the value is in forcing the agent
    # to reason explicitly in its trajectory, which improves decision quality.
    return f"[Thought noted] {thought}"
