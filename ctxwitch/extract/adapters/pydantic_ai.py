"""PydanticAI adapter.

    from pydantic_ai import Agent

    agent = Agent(
        "openai:gpt-4o",
        system_prompt="You are a travel booking assistant.",
        instructions="Answer in English.",
        output_type=Itinerary,
        model_settings={"temperature": 0.2},
        tools=[search_flights],
        toolsets=[MCPServerStdio("python", args=["mcp_server.py"])],
    )

    @agent.system_prompt
    def policy(ctx: RunContext[str]) -> str:
        return "Never book without confirmation."

    @agent.tool_plain
    def cancel_booking(booking_id: str) -> str: ...

The prompt is `system_prompt` + `instructions` + every `@agent.system_prompt`
/ `@agent.instructions` function (read when the function just returns a
string), in source order. `@agent.tool` / `@agent.tool_plain` functions are
tools; `@agent.output_validator` functions are registered agent logic.
"""

from __future__ import annotations

import ast
from typing import Optional

from ctxwitch.extract.adapters._common import Reader
from ctxwitch.extract.ast_utils import SymbolResolver, first_line, get_arg, get_kwarg
from ctxwitch.extract.base import BehavioralSnapshot, FrameworkAdapter, register_adapter
from ctxwitch.extract.frameworks import resolve_framework, tail

_FW = "pydantic-ai"


@register_adapter
class PydanticAIAdapter(FrameworkAdapter):
    name = _FW

    def matches(self, call: ast.Call, resolver: SymbolResolver) -> bool:
        return tail(call) == "Agent" and resolve_framework(call, resolver) == _FW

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
        rd.add_prompt(rd.text_list(get_kwarg(call, "system_prompt")))
        rd.add_prompt(rd.text_list(get_kwarg(call, "instructions")))

        decorated = rd.decorated(assigned_to) if assigned_to else []
        for attr, fn in decorated:
            if attr in {"system_prompt", "instructions"}:
                rd.add_prompt(rd.function_text(fn.name))
        rd.finish_prompt()

        rd.model(get_arg(call, 0, "model"))
        rd.model_settings(get_kwarg(call, "model_settings"))
        rd.output_schema(get_kwarg(call, "output_type") or get_kwarg(call, "result_type"))
        rd.tools(get_kwarg(call, "tools"))
        for attr, fn in decorated:
            if attr in {"tool", "tool_plain"}:
                rd.function_tool(fn.name)
            elif attr in {"output_validator", "result_validator"}:
                rd.register_function("guardrail", fn.name)

        for key in ("toolsets", "mcp_servers"):
            node = get_kwarg(call, key)
            elts = rd.elements(node, "mcp_servers") if node is not None else None
            for elt in elts or []:
                target = resolver.binding(elt) if isinstance(elt, ast.Name) else elt
                if isinstance(target, ast.Call) and tail(target) in {"FunctionToolset"}:
                    resolver.consume(target)
                    rd.tools(get_arg(target, 0, "tools"))
                elif isinstance(target, ast.Call):
                    resolver.consume(target)
                    rd.add_mcp(rd.mcp_from_call(target, elt.id if isinstance(elt, ast.Name) else ""))
                else:
                    rd.dynamic("mcp_servers", elt)

        rd.limit("retries", get_kwarg(call, "retries"))
        rd.limit("output_retries", get_kwarg(call, "output_retries"))
        strategy = resolver.resolve(get_kwarg(call, "end_strategy"))
        if isinstance(strategy, str):
            snap.autonomy["end_strategy"] = strategy
        return snap
