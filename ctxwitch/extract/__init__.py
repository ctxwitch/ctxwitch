"""Behavioral-surface extraction from agent code.

Turns framework code (Google ADK, OpenAI Agents SDK, PydanticAI, CrewAI, Agno,
AutoGen, LangChain/LangGraph, Claude Agent SDK, raw Anthropic/OpenAI/Gemini
calls) and prompt/config files into
the canonical snapshot CBIA already understands, so `witch diff` works on a
repo of Python agents — not just on witch.yaml. Static/AST-based: scanning
never imports or executes the target code.

    from ctxwitch.extract import extract_from_file, diff_code

    snap = extract_from_file("agent.py", framework="adk")
    report, old, new = diff_code(old_src, new_src, framework="adk")
"""

from __future__ import annotations

from ctxwitch.extract.base import (
    BehavioralSnapshot,
    ToolSpec,
    adapter_names,
)
from ctxwitch.extract.extractor import (
    diff_code,
    extract_from_file,
    extract_snapshot,
    extract_snapshots,
)
from ctxwitch.extract.scope import PathScope, classify_path, detect_moves, is_analyzed

# Import adapters for their registration side effects. Order matters only
# for ties: framework adapters claim calls by import origin; the raw-SDK
# generic adapter is the last resort.
from ctxwitch.extract.adapters import openai_agents as _openai_agents  # noqa: F401
from ctxwitch.extract.adapters import pydantic_ai as _pydantic_ai  # noqa: F401
from ctxwitch.extract.adapters import crewai as _crewai  # noqa: F401
from ctxwitch.extract.adapters import agno as _agno  # noqa: F401
from ctxwitch.extract.adapters import autogen as _autogen  # noqa: F401
from ctxwitch.extract.adapters import claude_agent_sdk as _claude_agent_sdk  # noqa: F401
from ctxwitch.extract.adapters import adk as _adk  # noqa: F401
from ctxwitch.extract.adapters import langchain as _langchain  # noqa: F401
from ctxwitch.extract.adapters import generic as _generic  # noqa: F401

__all__ = [
    "BehavioralSnapshot",
    "ToolSpec",
    "adapter_names",
    "extract_snapshot",
    "extract_snapshots",
    "extract_from_file",
    "diff_code",
    "PathScope",
    "classify_path",
    "detect_moves",
    "is_analyzed",
]
