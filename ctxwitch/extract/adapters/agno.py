"""Agno adapter (formerly phidata): `agno.agent.Agent` and `agno.team.Team`.

    from agno.agent import Agent
    from agno.models.openai import OpenAIChat

    agent = Agent(
        model=OpenAIChat(id="gpt-4o", temperature=0.2),
        description="You are a helpful HR assistant.",
        instructions=["Only answer HR questions.", "Never share salaries."],
        expected_output="A short answer.",
        tools=[DuckDuckGoTools()],
        tool_call_limit=5,
        markdown=True,
    )

The prompt is `system_message` when set (it replaces Agno's generated system
message), else `description` + `instructions` (str or list) +
`expected_output` + `additional_context`, the way Agno assembles it.
Display flags (`markdown`, `show_tool_calls`, `debug_mode`) are not read.
"""

from __future__ import annotations

import ast
from typing import Optional

from ctxwitch.extract.adapters._common import Reader
from ctxwitch.extract.ast_utils import SymbolResolver, first_line, get_kwarg
from ctxwitch.extract.base import BehavioralSnapshot, FrameworkAdapter, register_adapter
from ctxwitch.extract.frameworks import resolve_framework, tail

_FW = "agno"


@register_adapter
class AgnoAdapter(FrameworkAdapter):
    name = _FW

    def matches(self, call: ast.Call, resolver: SymbolResolver) -> bool:
        return tail(call) in {"Agent", "Team"} and resolve_framework(call, resolver) == _FW

    def extract(self, call: ast.Call, assigned_to: Optional[str],
                resolver: SymbolResolver) -> Optional[BehavioralSnapshot]:
        name_val, ok = resolver.resolve_str(get_kwarg(call, "name"))
        snap = BehavioralSnapshot(
            name=name_val if ok else (assigned_to or "agent"),
            source_framework=_FW,
            source_file=resolver.source_file,
            source_line=first_line(call),
            agent_symbol=assigned_to or "",
        )
        rd = Reader(snap, resolver)
        system_message = get_kwarg(call, "system_message")
        if system_message is not None:
            rd.add_prompt(rd.text(system_message))
        else:
            rd.add_prompt(rd.text(get_kwarg(call, "description")))
            rd.add_prompt(rd.text(get_kwarg(call, "role")))
            rd.add_prompt(rd.text_list(get_kwarg(call, "instructions"), bullet="- "))
            expected = rd.text(get_kwarg(call, "expected_output"))
            if expected:
                rd.add_prompt(f"The output must be: {expected}")
            rd.add_prompt(rd.text(get_kwarg(call, "additional_context")))
        rd.finish_prompt()

        rd.model(get_kwarg(call, "model"))
        rd.tools(get_kwarg(call, "tools"))
        rd.handoffs(get_kwarg(call, "members"))  # Team members
        rd.limit("tool_call_limit", get_kwarg(call, "tool_call_limit"))
        rd.output_schema(get_kwarg(call, "response_model") or get_kwarg(call, "output_schema"))
        reasoning = rd.boolean(get_kwarg(call, "reasoning"), "reasoning")
        if reasoning is not None:
            snap.reasoning["enabled"] = reasoning
        # Cross-session memory only (in-session chat history is not MEMORY_POLICY).
        for flag in ("enable_user_memories", "enable_agentic_memory"):
            val = rd.boolean(get_kwarg(call, flag), "memory")
            if val is not None:
                snap.memory["enabled"] = bool(snap.memory.get("enabled")) or val
        mode = resolver.resolve(get_kwarg(call, "mode"))
        if isinstance(mode, str):
            snap.autonomy["team_mode"] = mode
        return snap
