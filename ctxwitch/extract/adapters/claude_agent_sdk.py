"""Claude Agent SDK adapter (`claude_agent_sdk`, formerly `claude_code_sdk`).

    from claude_agent_sdk import ClaudeAgentOptions, query

    options = ClaudeAgentOptions(
        system_prompt="You are a repository maintenance agent.",
        allowed_tools=["Read", "Grep", "Edit"],
        permission_mode="default",
        max_turns=20,
        mcp_servers={"github": {"command": "npx", "args": [...]}},
        agents={"reviewer": AgentDefinition(description=..., prompt=..., tools=[...])},
    )

`permission_mode` is the human-approval switch (plan < default < acceptEdits
< bypassPermissions); `allowed_tools` / `disallowed_tools` are the tool
surface; `can_use_tool` is a registered approval callback.
"""

from __future__ import annotations

import ast
from typing import Optional

from ctxwitch.extract.adapters._common import Reader
from ctxwitch.extract.ast_utils import SymbolResolver, first_line, get_kwarg
from ctxwitch.extract.base import BehavioralSnapshot, FrameworkAdapter, ToolSpec, register_adapter
from ctxwitch.extract.frameworks import call_framework, tail

_FW = "claude-agent-sdk"


@register_adapter
class ClaudeAgentSDKAdapter(FrameworkAdapter):
    name = _FW

    def matches(self, call: ast.Call, resolver: SymbolResolver) -> bool:
        t = tail(call)
        if t not in {"ClaudeAgentOptions", "ClaudeCodeOptions", "AgentDefinition"}:
            return False
        fw = call_framework(call, resolver)
        return fw == _FW or (fw is None and not resolver.is_imported(t))

    def extract(self, call: ast.Call, assigned_to: Optional[str],
                resolver: SymbolResolver) -> Optional[BehavioralSnapshot]:
        snap = BehavioralSnapshot(
            name=assigned_to or tail(call),
            source_framework=_FW,
            source_file=resolver.source_file,
            source_line=first_line(call),
            agent_symbol=assigned_to or "",
        )
        rd = Reader(snap, resolver)
        sp = get_kwarg(call, "system_prompt") or get_kwarg(call, "prompt")
        if isinstance(sp, ast.Dict):
            val = resolver.resolve(sp)
            if isinstance(val, dict):
                preset = val.get("preset")
                append = val.get("append")
                if isinstance(preset, str):
                    rd.add_prompt(f"[preset: {preset}]")
                if isinstance(append, str):
                    rd.add_prompt(append)
        else:
            rd.add_prompt(rd.text(sp))
        rd.add_prompt(rd.text(get_kwarg(call, "append_system_prompt")))
        rd.add_prompt(rd.text(get_kwarg(call, "description")))
        rd.finish_prompt()

        rd.model(get_kwarg(call, "model"))
        for key in ("allowed_tools", "tools"):
            node = get_kwarg(call, key)
            if node is None:
                continue
            val = resolver.resolve(node)
            if isinstance(val, list) and all(isinstance(v, str) for v in val):
                for name in val:
                    snap.tools.append(ToolSpec(name=name, source="builtin"))
            else:
                rd.dynamic("tool_definitions", node)
        dis = resolver.resolve(get_kwarg(call, "disallowed_tools"))
        if isinstance(dis, list):
            snap.guardrails["blocked_tools"] = sorted(str(v) for v in dis)
        mode = get_kwarg(call, "permission_mode")
        if mode is not None:
            val = resolver.resolve(mode)
            if isinstance(val, str):
                snap.hitl["permission_mode"] = val
            else:
                rd.dynamic("hitl", mode)
        elif tail(call) != "AgentDefinition":
            snap.hitl["permission_mode"] = "default"
        rd.limit("max_turns", get_kwarg(call, "max_turns"))
        budget = rd.number(get_kwarg(call, "max_thinking_tokens"), "reasoning")
        if budget is not None:
            snap.reasoning["thinking"] = "enabled" if budget else "disabled"
            if budget:
                snap.reasoning["budget_tokens"] = int(budget)
        rd.mcp_servers(get_kwarg(call, "mcp_servers"))
        agents = get_kwarg(call, "agents")
        if isinstance(agents, ast.Dict):
            for k in agents.keys:
                name = resolver.resolve(k) if k is not None else None
                if isinstance(name, str):
                    snap.handoffs.append(name)
        elif agents is not None:
            rd.dynamic("handoffs", agents)
        names = rd.register_callables("callback", get_kwarg(call, "can_use_tool"))
        if names:
            snap.hitl["approval_callback"] = names[0]
        return snap
