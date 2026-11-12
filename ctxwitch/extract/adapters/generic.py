"""Generic raw-SDK adapter — Anthropic / OpenAI / Gemini / LiteLLM direct calls.

Catches agents written without a framework, against the model SDK directly:

    resp = client.messages.create(
        model="claude-sonnet-4-20250514",
        system=SUPPORT_PROMPT,
        temperature=0.3,
        tools=[{"name": "search_kb", "description": "..."}],
        messages=[...],
    )

Maps the system prompt wherever the SDK puts it — Anthropic `system=` (a
string or a list of content blocks), OpenAI Responses `instructions=`, the
first system/developer message of `messages=` (a literal, a module constant,
or `CONSTANT + [...]`), Gemini `config.system_instruction` — plus `model`,
`temperature`, `max_tokens`, inline tool dicts, and the control-loop knobs:
`tool_choice`, `response_format` / `text.format`, `reasoning_effort` /
`reasoning`, `thinking`, and MCP servers. This is the lowest-common-denominator
adapter and runs whenever no framework-specific adapter claims a call.
"""

from __future__ import annotations

import ast
from typing import List, Optional

from ctxwitch.extract.adapters._common import Reader
from ctxwitch.extract.ast_utils import (
    UNRESOLVED,
    SymbolResolver,
    call_name,
    first_line,
    get_kwarg,
)
from ctxwitch.extract.base import BehavioralSnapshot, FrameworkAdapter, register_adapter

# Trailing call names that denote a model completion call.
_COMPLETION_CALLS = {
    "create",   # client.messages.create / client.chat.completions.create
    "complete",
    "generate",
    "parse",    # client.beta.chat.completions.parse / client.responses.parse
    "stream",
    "completion",   # litellm.completion
    "acompletion",
}
_COMPLETION_TAILS = ("messages.create", "completions.create", "responses.create",
                     "completions.parse", "responses.parse", "messages.stream",
                     "models.generate_content", "models.generate_content_stream",
                     "chats.create")
_SYSTEM_ROLES = ("system", "developer")


@register_adapter
class GenericSDKAdapter(FrameworkAdapter):
    name = "generic"

    def matches(self, call: ast.Call, resolver: SymbolResolver) -> bool:
        cname = call_name(call)
        if not cname:
            return False
        if any(cname.endswith(tail) for tail in _COMPLETION_TAILS):
            return True
        # A `.create(...)` with model= present is very likely a completion call.
        if cname.split(".")[-1] in _COMPLETION_CALLS:
            return get_kwarg(call, "model") is not None
        return False

    def extract(
        self,
        call: ast.Call,
        assigned_to: Optional[str],
        resolver: SymbolResolver,
    ) -> Optional[BehavioralSnapshot]:
        snap = BehavioralSnapshot(
            name=assigned_to or "agent",
            source_framework=self.name,
            source_file=resolver.source_file,
            source_line=first_line(call),
            agent_symbol=assigned_to or "",
        )
        rd = Reader(snap, resolver)

        # system prompt: Anthropic `system=`, Responses `instructions=`, else
        # the first system/developer message.
        sys_node = get_kwarg(call, "system")
        if sys_node is None:
            sys_node = get_kwarg(call, "instructions")
        if sys_node is not None:
            rd.add_prompt(self._system_value(sys_node, rd, resolver))
        else:
            rd.add_prompt(self._system_from_messages(call, rd, resolver))

        config = get_kwarg(call, "config")
        if isinstance(config, ast.Name) and isinstance(resolver.binding(config), ast.Call):
            config = resolver.binding(config)
        if isinstance(config, ast.Call):  # google-genai GenerateContentConfig(...)
            rd.add_prompt(rd.text(get_kwarg(config, "system_instruction")))
        rd.finish_prompt()

        model_node = get_kwarg(call, "model")
        rd.model(model_node)

        rd.temperature(get_kwarg(call, "temperature"))
        for kw in ("max_tokens", "max_output_tokens", "max_completion_tokens"):
            if get_kwarg(call, kw) is not None:
                rd.max_tokens(get_kwarg(call, kw))
                break
        for key in ("top_p", "frequency_penalty", "presence_penalty"):
            rd.sampling(key, get_kwarg(call, key))

        rd.tools(get_kwarg(call, "tools"))
        rd.tool_choice(get_kwarg(call, "tool_choice"))
        rd.mcp_servers(get_kwarg(call, "mcp_servers"))

        rf = get_kwarg(call, "response_format") or get_kwarg(call, "text_format")
        if rf is not None:
            rd.output_schema(rf)
        text_cfg = get_kwarg(call, "text")
        if text_cfg is not None:
            val = resolver.resolve(text_cfg)
            if isinstance(val, dict) and isinstance(val.get("format"), dict):
                from ctxwitch.extract.adapters._common import schema_from_dict

                schema = schema_from_dict(val["format"])
                if schema:
                    snap.output_schema = schema
            elif val is UNRESOLVED:
                rd.dynamic("output_schema", text_cfg)

        rd.reasoning_effort(get_kwarg(call, "reasoning_effort"))
        rd.reasoning_dict(get_kwarg(call, "reasoning"))
        rd.thinking(get_kwarg(call, "thinking"))

        if isinstance(config, ast.Call):
            rd.temperature(get_kwarg(config, "temperature"))
            rd.max_tokens(get_kwarg(config, "max_output_tokens"))
            for key in ("top_p", "frequency_penalty", "presence_penalty"):
                rd.sampling(key, get_kwarg(config, key))
            rd.tools(get_kwarg(config, "tools"))
            rd.thinking(get_kwarg(config, "thinking_config"))
            mime = resolver.resolve(get_kwarg(config, "response_mime_type"))
            if get_kwarg(config, "response_schema") is not None:
                rd.output_schema(get_kwarg(config, "response_schema"))
            elif isinstance(mime, str) and "json" in mime:
                snap.output_schema = {"type": "json_object"}
        return snap

    def _system_value(self, node, rd: Reader, resolver: SymbolResolver) -> Optional[str]:
        """Anthropic `system=`: a string, or a list of content blocks."""
        target = node
        if isinstance(node, ast.Name) and isinstance(resolver.binding(node), (ast.List, ast.Tuple)):
            target = resolver.binding(node)
        if isinstance(target, (ast.List, ast.Tuple)):
            parts: List[str] = []
            for elt in target.elts:
                text_node = None
                if isinstance(elt, ast.Dict):
                    for k, v in zip(elt.keys, elt.values):
                        if isinstance(k, ast.Constant) and k.value == "text":
                            text_node = v
                else:
                    text_node = elt
                if text_node is None:
                    continue
                val = rd.text(text_node)
                if val is not None:
                    parts.append(val)
            return "\n\n".join(parts) if parts else None
        return rd.text(node)

    def _system_from_messages(self, call, rd: Reader, resolver: SymbolResolver) -> Optional[str]:
        """System/developer message text from messages=[...] (literal or constant)."""
        messages = get_kwarg(call, "messages")
        if messages is None:
            messages = get_kwarg(call, "input")
            if messages is not None and not isinstance(messages, (ast.List, ast.Tuple, ast.Name)):
                return None
        if messages is None:
            return None
        elts = self._message_elements(messages, resolver)
        if elts is None:
            # messages built at runtime: only a change to *how* they're built
            # is visible; say so instead of reading it as "no system prompt".
            rd.dynamic("system_prompt", messages)
            return None
        for elt in elts:
            if not isinstance(elt, ast.Dict):
                continue
            role = content = None
            for k, v in zip(elt.keys, elt.values):
                key = resolver.resolve(k) if k is not None else None
                if key == "role":
                    role = resolver.resolve(v)
                elif key == "content":
                    content = v
            if role in _SYSTEM_ROLES and content is not None:
                return rd.text(content)
        return None

    def _message_elements(self, node, resolver: SymbolResolver, _depth: int = 0):
        if _depth > 4:
            return None
        if isinstance(node, (ast.List, ast.Tuple)):
            return list(node.elts)
        if isinstance(node, ast.Name):
            bound = resolver.binding(node)
            if isinstance(bound, (ast.List, ast.Tuple, ast.BinOp)):
                return self._message_elements(bound, resolver, _depth + 1)
            return None
        if isinstance(node, ast.BinOp) and isinstance(node.op, ast.Add):
            left = self._message_elements(node.left, resolver, _depth + 1)
            if left:
                return left  # the system message is the first element
            return self._message_elements(node.right, resolver, _depth + 1)
        return None
