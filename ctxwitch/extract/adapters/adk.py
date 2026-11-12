"""Google ADK adapter.

Recognizes the ADK agent constructors, e.g.:

    from google.adk.agents import LlmAgent

    root_agent = LlmAgent(
        name="support",
        model="gemini-2.0-flash",
        instruction=SUPPORT_PROMPT,
        tools=[search_kb, lookup_account, escalate],
    )

Maps ADK's `instruction` (+ `global_instruction`) -> system_prompt, `model`
(a string or `LiteLlm(model=...)`) -> model,
`generate_content_config.temperature` (or a top-level `temperature`) ->
temperature, the `tools=[...]` list -> tool_definitions (each tool's
description from the referenced function's docstring), `sub_agents` ->
handoffs, `output_schema`, the planner's thinking budget, `LoopAgent`'s
`max_iterations`, and agent callbacks as registered agent logic.

v0.4: the adapter only claims calls imported from `google.adk` — or, for an
un-imported constructor, calls whose keyword arguments look like ADK — so
other frameworks' `Agent(...)` reach their own adapters.
"""

from __future__ import annotations

import ast
from typing import Optional

from ctxwitch.extract.adapters._common import Reader
from ctxwitch.extract.ast_utils import SymbolResolver, call_name, first_line, get_kwarg
from ctxwitch.extract.base import BehavioralSnapshot, FrameworkAdapter, register_adapter
from ctxwitch.extract.frameworks import resolve_framework

# ADK agent constructor names, matched on the trailing identifier so both
# `LlmAgent(...)` and `agents.LlmAgent(...)` / `adk.Agent(...)` are caught.
_ADK_CTORS = {"LlmAgent", "Agent", "SequentialAgent", "LoopAgent", "ParallelAgent"}

# Tool-name substrings that conventionally require human confirmation. ADK
# had no declarative flag for this, so we infer it (and record nothing false:
# only a positive hit sets the flag). A declared `require_confirmation=` on a
# FunctionTool takes precedence.
_CONFIRM_HINTS = ("escalate", "delete", "refund", "transfer", "purchase", "approve")

_CALLBACKS = ("before_agent_callback", "after_agent_callback", "before_model_callback",
              "after_model_callback", "before_tool_callback", "after_tool_callback")


@register_adapter
class ADKAdapter(FrameworkAdapter):
    name = "adk"

    def matches(self, call: ast.Call, resolver: SymbolResolver) -> bool:
        cname = call_name(call)
        if not cname or cname.split(".")[-1] not in _ADK_CTORS:
            return False
        fw = resolve_framework(call, resolver)
        if fw is None:
            # Not imported and no tell-tale kwargs: keep the v0.3 behavior of
            # treating a bare LlmAgent/Agent(...) as ADK.
            head = cname.split(".")[0]
            return not resolver.is_imported(head)
        return fw == "adk"

    def extract(
        self,
        call: ast.Call,
        assigned_to: Optional[str],
        resolver: SymbolResolver,
    ) -> Optional[BehavioralSnapshot]:
        name_val, ok = resolver.resolve_str(get_kwarg(call, "name"))
        agent_name = name_val if ok else (assigned_to or "agent")

        snap = BehavioralSnapshot(
            name=agent_name,
            source_framework=self.name,
            source_file=resolver.source_file,
            source_line=first_line(call),
            agent_symbol=assigned_to or "",
        )
        rd = Reader(snap, resolver)

        # instruction (+ global_instruction) -> system_prompt
        instr_node = get_kwarg(call, "instruction")
        if instr_node is None:
            instr_node = get_kwarg(call, "system_instruction")
        rd.add_prompt(rd.text(get_kwarg(call, "global_instruction")))
        rd.add_prompt(rd.text(instr_node))
        rd.finish_prompt()

        rd.model(get_kwarg(call, "model"))

        # temperature: top-level, or nested in generate_content_config=...
        temp_node = get_kwarg(call, "temperature")
        cfg = get_kwarg(call, "generate_content_config")
        if isinstance(cfg, ast.Name) and isinstance(resolver.binding(cfg), ast.Call):
            cfg = resolver.binding(cfg)
        if isinstance(cfg, ast.Call):
            if temp_node is None:
                temp_node = get_kwarg(cfg, "temperature")
            rd.max_tokens(get_kwarg(cfg, "max_output_tokens"))
            for key in ("top_p", "frequency_penalty", "presence_penalty"):
                rd.sampling(key, get_kwarg(cfg, key))
            rd.thinking(get_kwarg(cfg, "thinking_config"))
        rd.temperature(temp_node)

        rd.tools(get_kwarg(call, "tools"), infer_confirm=_infer_confirm)
        rd.handoffs(get_kwarg(call, "sub_agents"))
        rd.output_schema(get_kwarg(call, "output_schema"))
        rd.limit("max_iterations", get_kwarg(call, "max_iterations"))

        planner = get_kwarg(call, "planner")
        if isinstance(planner, ast.Call):
            rd.thinking(get_kwarg(planner, "thinking_config"))

        for flag in ("disallow_transfer_to_parent", "disallow_transfer_to_peers"):
            val = rd.boolean(get_kwarg(call, flag), "autonomy")
            if val is not None:
                snap.autonomy[flag] = val

        for cb in _CALLBACKS:
            rd.register_callables("callback", get_kwarg(call, cb))
        return snap


def _infer_confirm(tool_name: str) -> bool:
    low = tool_name.lower()
    return any(h in low for h in _CONFIRM_HINTS)
