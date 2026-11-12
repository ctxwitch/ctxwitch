"""OpenAI Agents SDK adapter (`pip install openai-agents`, imported as `agents`).

    from agents import Agent, ModelSettings, Runner, function_tool

    triage = Agent(
        name="Triage",
        instructions="Route each request to the right specialist.",
        model="gpt-4.1",
        model_settings=ModelSettings(temperature=0.2, tool_choice="auto"),
        tools=[lookup_order, WebSearchTool()],
        handoffs=[billing_agent, handoff(refund_agent)],
        output_type=TicketTriage,
        mcp_servers=[fs_server],
        input_guardrails=[block_pii],
    )
    Runner.run_sync(triage, question, max_turns=10)

`instructions` may be a string or a function returning one; `handoff_description`
(what other agents read when routing to this one) is part of the prompt
surface. Guardrail functions are registered agent logic. `Runner.run*`
calls become a small "run" snapshot carrying `max_turns`.
"""

from __future__ import annotations

import ast
from typing import Optional

from ctxwitch.extract.adapters._common import Reader, agent_label
from ctxwitch.extract.ast_utils import SymbolResolver, first_line, get_arg, get_kwarg
from ctxwitch.extract.base import BehavioralSnapshot, FrameworkAdapter, register_adapter
from ctxwitch.extract.frameworks import name_framework, resolve_framework, tail

_FW = "openai-agents"


@register_adapter
class OpenAIAgentsAdapter(FrameworkAdapter):
    name = _FW

    def matches(self, call: ast.Call, resolver: SymbolResolver) -> bool:
        t = tail(call)
        if t == "Agent":
            return resolve_framework(call, resolver) == _FW
        if t in {"run", "run_sync", "run_streamed"} and isinstance(call.func, ast.Attribute):
            owner = call.func.value
            return (isinstance(owner, ast.Name) and owner.id == "Runner"
                    and name_framework("Runner", resolver) == _FW
                    and get_kwarg(call, "max_turns") is not None)
        return False

    def extract(self, call: ast.Call, assigned_to: Optional[str],
                resolver: SymbolResolver) -> Optional[BehavioralSnapshot]:
        if tail(call) != "Agent":
            return self._run_snapshot(call, resolver)

        name_val, ok = resolver.resolve_str(get_kwarg(call, "name"))
        snap = BehavioralSnapshot(
            name=name_val if ok else (assigned_to or "agent"),
            source_framework=_FW,
            source_file=resolver.source_file,
            source_line=first_line(call),
            agent_symbol=assigned_to or "",
        )
        rd = Reader(snap, resolver)
        rd.add_prompt(rd.text(get_kwarg(call, "instructions")))
        rd.add_prompt(rd.text(get_kwarg(call, "prompt")))
        hd = rd.text(get_kwarg(call, "handoff_description"))
        if hd:
            rd.add_prompt(f"Handoff description: {hd}")
        rd.finish_prompt()

        rd.model(get_kwarg(call, "model"))
        rd.model_settings(get_kwarg(call, "model_settings"))
        rd.tools(get_kwarg(call, "tools"))
        rd.handoffs(get_kwarg(call, "handoffs"))
        rd.mcp_servers(get_kwarg(call, "mcp_servers"))
        rd.output_schema(get_kwarg(call, "output_type"))

        behavior = get_kwarg(call, "tool_use_behavior")
        if behavior is not None:
            val = resolver.resolve(behavior)
            if isinstance(val, str):
                snap.autonomy["tool_use_behavior"] = val
            elif isinstance(val, dict):
                snap.autonomy["tool_use_behavior"] = "stop_at_tools"
            else:
                rd.dynamic("autonomy", behavior)
        reset = rd.boolean(get_kwarg(call, "reset_tool_choice"), "autonomy")
        if reset is not None:
            snap.autonomy["reset_tool_choice"] = reset

        guard_in = rd.register_callables("guardrail", get_kwarg(call, "input_guardrails"))
        guard_out = rd.register_callables("guardrail", get_kwarg(call, "output_guardrails"))
        if guard_in:
            snap.guardrails["input_filters"] = sorted(guard_in)
        if guard_out:
            snap.guardrails["output_filters"] = sorted(guard_out)
        return snap

    def _run_snapshot(self, call: ast.Call, resolver: SymbolResolver) -> Optional[BehavioralSnapshot]:
        target = get_arg(call, 0, "starting_agent")
        label = agent_label(target, resolver) or "agent"
        snap = BehavioralSnapshot(
            name=f"Runner({label})",
            source_framework=_FW,
            source_file=resolver.source_file,
            source_line=first_line(call),
            kind="run",
        )
        rd = Reader(snap, resolver)
        rd.limit("max_turns", get_kwarg(call, "max_turns"))
        return snap

