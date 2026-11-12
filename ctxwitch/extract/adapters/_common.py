"""Shared readers for framework adapters.

Every agent framework spells the same behavioral surface differently —
`instruction` / `instructions` / `system_prompt` / `system_message`, a model
string or a model-client object, tools as functions, decorated functions,
tool objects, MCP servers or raw dicts. `Reader` maps all of those onto a
BehavioralSnapshot and, crucially, records every value it could *not* read
(with a fingerprint) instead of leaving a silent blank.
"""

from __future__ import annotations

import ast
import re
from typing import Any, Dict, List, Optional, Tuple

from ctxwitch.extract.ast_utils import (
    UNRESOLVED,
    SymbolResolver,
    _contains_unresolved,
    _dotted_name,
    call_name,
    first_line,
    get_arg,
    get_kwarg,
    short_source,
)
from ctxwitch.extract.base import BehavioralSnapshot, ToolSpec

# Model-constructor keyword that carries the model id, in priority order.
_MODEL_ID_KWARGS = ("model", "model_name", "id", "model_id", "azure_deployment",
                    "deployment_name", "deployment_id")

# Callables whose result is a chat model / model client (tail names).
MODEL_CTORS = {
    # LangChain
    "ChatOpenAI", "AzureChatOpenAI", "ChatAnthropic", "ChatGoogleGenerativeAI",
    "ChatVertexAI", "ChatOllama", "ChatBedrock", "ChatBedrockConverse", "ChatMistralAI",
    "ChatGroq", "ChatFireworks", "ChatTogether", "ChatDeepSeek", "ChatXAI", "ChatCohere",
    "ChatLiteLLM", "init_chat_model", "ChatAnthropicVertex",
    # Agno
    "OpenAIChat", "OpenAIResponses", "Claude", "Gemini", "Groq", "Ollama", "AzureOpenAI",
    "AwsBedrock", "DeepSeek", "xAI", "MistralChat", "LiteLLM",
    # AutoGen
    "OpenAIChatCompletionClient", "AzureOpenAIChatCompletionClient",
    "AnthropicChatCompletionClient", "OllamaChatCompletionClient",
    # PydanticAI
    "OpenAIModel", "OpenAIChatModel", "OpenAIResponsesModel", "AnthropicModel",
    "GoogleModel", "GeminiModel", "GroqModel", "MistralModel", "BedrockConverseModel",
    # OpenAI Agents SDK / ADK / CrewAI
    "LitellmModel", "OpenAIChatCompletionsModel", "LiteLlm", "LLM",
}

# Tool objects that are really MCP server connections (tail names).
MCP_CTORS = {
    "MCPServerStdio", "MCPServerSse", "MCPServerStreamableHttp", "MCPServerStreamableHTTP",
    "MCPServerSSE", "MCPServerHTTP", "MCPToolset", "McpToolset", "MCPTools",
    "MultiMCPTools", "McpWorkbench", "MultiServerMCPClient", "StdioServerParams",
    "SseServerParams", "StreamableHttpServerParams", "StdioServerParameters",
    "MCPServerAdapter",
}

# Wrappers that turn a function into a tool (tail names).
_FUNCTION_TOOL_WRAPPERS = {"FunctionTool", "function_tool", "tool", "Tool", "StructuredTool",
                           "from_function", "from_defaults", "LongRunningFunctionTool",
                           "FunctionToolset"}

_APPROVAL_KWARGS = ("require_confirmation", "requires_confirmation", "needs_approval",
                    "requires_approval", "require_approval")

_OUTPUT_WRAPPERS = {"AgentOutputSchema", "ToolOutput", "NativeOutput", "PromptedOutput",
                    "TextOutput", "StructuredDict"}


class Reader:
    """Reads keyword values into one snapshot, tracking what it couldn't read."""

    def __init__(self, snap: BehavioralSnapshot, resolver: SymbolResolver):
        self.snap = snap
        self.r = resolver
        self._prompt_parts: List[str] = []
        self._tool_names: Dict[str, int] = {}

    # ── unreadable values ────────────────────────────────────────────────

    def dynamic(self, field: str, nodes) -> None:
        nodes = [n for n in (nodes if isinstance(nodes, list) else [nodes]) if n is not None]
        if not nodes:
            self.snap.mark_dynamic(field)
            return
        self.snap.mark_dynamic(
            field,
            fingerprint=self.r.fingerprint(nodes),
            expr=", ".join(short_source(n, 60) for n in nodes),
        )

    # ── text / prompts ───────────────────────────────────────────────────

    def text(self, node: Optional[ast.AST], field: str = "system_prompt") -> Optional[str]:
        """Static text of a string expression (placeholders for runtime parts)."""
        if node is None:
            return None
        if isinstance(node, ast.Name) and node.id in self.r.functions:
            return self.function_text(node.id, field)
        tmpl = self.r.resolve_template(node)
        if tmpl.static:
            return tmpl.text
        if tmpl.readable:
            self.dynamic(field, tmpl.dynamic)
            return tmpl.text
        self.dynamic(field, node)
        return None

    def function_text(self, fn_name: str, field: str = "system_prompt") -> Optional[str]:
        """Prompt returned by a function (`instructions=fn`, `@agent.system_prompt`)."""
        ret = self.r.single_return(fn_name)
        if ret is not None:
            tmpl = self.r.resolve_template(ret)
            if tmpl.readable:
                if not tmpl.static:
                    self.dynamic(field, tmpl.dynamic)
                return tmpl.text
        self.dynamic(field, ast.Name(id=fn_name, ctx=ast.Load()))
        return None

    def text_list(self, node: Optional[ast.AST], field: str = "system_prompt",
                  bullet: str = "") -> Optional[str]:
        """A str or list-of-str value (Agno/PydanticAI instructions)."""
        if node is None:
            return None
        target = node
        if isinstance(node, ast.Name) and isinstance(self.r.binding(node), (ast.List, ast.Tuple)):
            target = self.r.binding(node)
            self.r.used_names.add(node.id)
        if isinstance(target, (ast.List, ast.Tuple)):
            parts = []
            for elt in target.elts:
                if isinstance(elt, ast.Starred):
                    self.dynamic(field, elt)
                    continue
                val = self.text(elt, field)
                if val is not None:
                    parts.append(f"{bullet}{val}" if bullet else val)
            return "\n".join(parts) if parts else None
        return self.text(node, field)

    def add_prompt(self, text: Optional[str]) -> None:
        if text is not None and text.strip():
            self._prompt_parts.append(text.strip())

    def finish_prompt(self) -> None:
        if self._prompt_parts:
            self.snap.system_prompt = "\n\n".join(self._prompt_parts)

    # ── scalars ─────────────────────────────────────────────────────────

    def string(self, node: Optional[ast.AST], field: str) -> Optional[str]:
        if node is None:
            return None
        val, ok = self.r.resolve_str(node)
        if ok:
            return val
        self.dynamic(field, node)
        return None

    def number(self, node: Optional[ast.AST], field: str) -> Optional[float]:
        if node is None:
            return None
        val = self.r.resolve(node)
        if isinstance(val, bool):
            return None
        if isinstance(val, (int, float)):
            return val
        if val is None:
            return None
        self.dynamic(field, node)
        return None

    def boolean(self, node: Optional[ast.AST], field: str) -> Optional[bool]:
        if node is None:
            return None
        val = self.r.resolve(node)
        if isinstance(val, bool):
            return val
        if val is None:
            return None
        self.dynamic(field, node)
        return None

    def temperature(self, node: Optional[ast.AST]) -> None:
        val = self.number(node, "temperature")
        if val is not None:
            self.snap.temperature = float(val)

    def max_tokens(self, node: Optional[ast.AST]) -> None:
        val = self.number(node, "max_tokens")
        if val is not None:
            self.snap.max_tokens = int(val)

    def sampling(self, key: str, node: Optional[ast.AST]) -> None:
        val = self.number(node, "sampling")
        if val is not None:
            self.snap.sampling[key] = float(val)

    def limit(self, key: str, node: Optional[ast.AST]) -> None:
        if node is None:
            return
        val = self.r.resolve(node)
        if val is None:
            self.snap.limits[key] = None  # explicitly unlimited
            return
        if isinstance(val, (int, float)) and not isinstance(val, bool):
            self.snap.limits[key] = val
            return
        self.dynamic("limits", node)

    # ── model ───────────────────────────────────────────────────────────

    def model(self, node: Optional[ast.AST]) -> None:
        """A model id string, a model-client object, or a name bound to one."""
        if node is None:
            return
        target = node
        if isinstance(node, ast.Name):
            bound = self.r.binding(node)
            if isinstance(bound, ast.Call) and _tail(bound) in MODEL_CTORS:
                self.r.consume(bound)
                target = bound
        if isinstance(target, ast.Call) and _tail(target) in MODEL_CTORS:
            self.r.consume(target)
            self.model_ctor(target)
            return
        val, ok = self.r.resolve_str(target)
        if ok:
            self.snap.model = val
            return
        self.dynamic("model", node)

    def model_ctor(self, call: ast.Call) -> None:
        """Model id + sampling settings from a model-client constructor."""
        model_node = None
        for kw in _MODEL_ID_KWARGS:
            model_node = get_kwarg(call, kw)
            if model_node is not None:
                break
        if model_node is None and call.args:
            model_node = call.args[0]
        if model_node is not None:
            val, ok = self.r.resolve_str(model_node)
            if ok:
                self.snap.model = val
            else:
                self.dynamic("model", model_node)
        self.temperature(get_kwarg(call, "temperature"))
        for kw in ("max_tokens", "max_output_tokens", "max_completion_tokens", "num_predict"):
            if get_kwarg(call, kw) is not None:
                self.max_tokens(get_kwarg(call, kw))
                break
        for key in ("top_p", "frequency_penalty", "presence_penalty"):
            self.sampling(key, get_kwarg(call, key))
        self.reasoning_effort(get_kwarg(call, "reasoning_effort"))
        self.reasoning_dict(get_kwarg(call, "reasoning"))
        self.thinking(get_kwarg(call, "thinking"))
        self.model_settings(get_kwarg(call, "model_kwargs"))

    def model_settings(self, node: Optional[ast.AST]) -> None:
        """ModelSettings(...) / a settings dict: sampling, tool_choice, reasoning."""
        if node is None:
            return
        if isinstance(node, ast.Name):
            bound = self.r.binding(node)
            if bound is not None:
                node = bound
        if isinstance(node, ast.Call):
            kwargs = {kw.arg: kw.value for kw in node.keywords if kw.arg}
        elif isinstance(node, ast.Dict):
            kwargs = {}
            for k, v in zip(node.keys, node.values):
                key = self.r.resolve(k) if k is not None else None
                if isinstance(key, str):
                    kwargs[key] = v
        else:
            self.dynamic("sampling", node)
            return
        self.temperature(kwargs.get("temperature"))
        for kw in ("max_tokens", "max_output_tokens", "max_completion_tokens"):
            if kw in kwargs:
                self.max_tokens(kwargs[kw])
                break
        for key in ("top_p", "frequency_penalty", "presence_penalty"):
            self.sampling(key, kwargs.get(key))
        self.tool_choice(kwargs.get("tool_choice"))
        self.reasoning_dict(kwargs.get("reasoning"))
        self.reasoning_effort(kwargs.get("reasoning_effort"))
        self.thinking(kwargs.get("thinking") or kwargs.get("anthropic_thinking"))
        if "parallel_tool_calls" in kwargs:
            val = self.boolean(kwargs["parallel_tool_calls"], "autonomy")
            if val is not None:
                self.snap.autonomy["parallel_tool_calls"] = val

    # ── reasoning / tool choice / output ────────────────────────────────

    def reasoning_effort(self, node: Optional[ast.AST]) -> None:
        if node is None:
            return
        val = self.r.resolve(node)
        if isinstance(val, str):
            self.snap.reasoning["effort"] = val.lower()
        elif val is not None:
            self.dynamic("reasoning", node)

    def reasoning_dict(self, node: Optional[ast.AST]) -> None:
        """OpenAI `reasoning={"effort": ...}` / `Reasoning(effort=...)`."""
        if node is None:
            return
        if isinstance(node, ast.Call):
            self.reasoning_effort(get_kwarg(node, "effort"))
            return
        val = self.r.resolve(node)
        if isinstance(val, dict):
            effort = val.get("effort")
            if isinstance(effort, str):
                self.snap.reasoning["effort"] = effort.lower()
        elif val is not None and val is not UNRESOLVED:
            if isinstance(val, bool):
                self.snap.reasoning["enabled"] = val
        elif val is UNRESOLVED:
            self.dynamic("reasoning", node)

    def thinking(self, node: Optional[ast.AST]) -> None:
        """Anthropic `thinking={"type": "enabled", "budget_tokens": N}` and kin."""
        if node is None:
            return
        if isinstance(node, ast.Call):  # ThinkingConfig(thinking_budget=..., include_thoughts=...)
            budget = self.r.resolve(get_kwarg(node, "thinking_budget") or get_kwarg(node, "budget_tokens"))
            level = self.r.resolve(get_kwarg(node, "thinking_level"))
            if isinstance(budget, int) and not isinstance(budget, bool):
                self.snap.reasoning["thinking"] = "disabled" if budget == 0 else "enabled"
                if budget > 0:
                    self.snap.reasoning["budget_tokens"] = budget
            if isinstance(level, str):
                self.snap.reasoning["effort"] = level.lower()
            return
        val = self.r.resolve(node)
        if isinstance(val, dict):
            kind = val.get("type")
            if isinstance(kind, str):
                self.snap.reasoning["thinking"] = kind.lower()
            budget = val.get("budget_tokens")
            if isinstance(budget, int) and not isinstance(budget, bool):
                self.snap.reasoning["budget_tokens"] = budget
        elif isinstance(val, bool):
            self.snap.reasoning["thinking"] = "enabled" if val else "disabled"
        elif val is UNRESOLVED:
            self.dynamic("reasoning", node)

    def tool_choice(self, node: Optional[ast.AST]) -> None:
        if node is None:
            return
        val = self.r.resolve(node)
        norm = normalize_tool_choice(val)
        if norm:
            self.snap.tool_choice = norm
        elif val is not None:
            self.dynamic("tool_choice", node)

    def output_schema(self, node: Optional[ast.AST]) -> None:
        """output_type= / response_format= / output_schema= / result_type=."""
        if node is None:
            return
        schema = self._schema(node)
        if schema is None:
            self.dynamic("output_schema", node)
        elif schema:
            self.snap.output_schema = schema

    def _schema(self, node: ast.AST, _depth: int = 0) -> Optional[Dict[str, Any]]:
        if _depth > 4:
            return None
        if isinstance(node, ast.Constant) and node.value is None:
            return {}
        if isinstance(node, ast.Name):
            if node.id in {"str", "None"}:
                return {"type": "text"}
            if node.id in self.r.classes:
                return {"type": "class", "name": node.id, "fields": class_fields(self.r.classes[node.id])}
            bound = self.r.binding(node)
            if bound is not None and not isinstance(bound, ast.Name):
                return self._schema(bound, _depth + 1)
            return {"type": "class", "name": node.id}
        if isinstance(node, ast.Attribute):
            return {"type": "class", "name": _dotted_name(node) or node.attr}
        if isinstance(node, ast.Subscript):
            return {"type": "typed", "name": short_source(node)}
        if isinstance(node, ast.Call):
            if _tail(node) in _OUTPUT_WRAPPERS and node.args:
                return self._schema(node.args[0], _depth + 1)
            return None
        val = self.r.resolve(node)
        if isinstance(val, dict) and not _contains_unresolved(val):
            return schema_from_dict(val)
        return None

    # ── tools ───────────────────────────────────────────────────────────

    def elements(self, node: Optional[ast.AST], field: str) -> Optional[List[ast.AST]]:
        """List elements of a list-valued kwarg, following names and `a + b`."""
        if node is None:
            return None
        if isinstance(node, (ast.List, ast.Tuple)):
            return list(node.elts)
        if isinstance(node, ast.Name):
            bound = self.r.binding(node)
            if isinstance(bound, (ast.List, ast.Tuple, ast.BinOp)):
                self.r.used_names.add(node.id)
                return self.elements(bound, field)
        if isinstance(node, ast.BinOp) and isinstance(node.op, ast.Add):
            left = self.elements(node.left, field)
            right = self.elements(node.right, field)
            out: List[ast.AST] = []
            for side, sub in ((left, node.left), (right, node.right)):
                if side is None:
                    self.dynamic(field, sub)
                else:
                    out.extend(side)
            return out
        self.dynamic(field, node)
        return None

    def tools(self, node: Optional[ast.AST], infer_confirm=None) -> None:
        elts = self.elements(node, "tool_definitions")
        if elts is None:
            return
        for elt in elts:
            self.tool(elt, infer_confirm)

    def tool(self, node: ast.AST, infer_confirm=None) -> None:
        if isinstance(node, ast.Starred):
            self.dynamic("tool_definitions", node)
            return
        if isinstance(node, ast.Name):
            if node.id in self.r.functions:
                self.function_tool(node.id, infer_confirm=infer_confirm)
                return
            bound = self.r.binding(node)
            if isinstance(bound, ast.Call):
                if self._tool_call(bound, infer_confirm, symbol=node.id):
                    self.r.consume(bound)
                    return
            if isinstance(bound, ast.Dict):
                self._tool_dict(bound)
                return
            if bound is not None and not isinstance(bound, ast.Call):
                self.dynamic("tool_definitions", node)
                return
            # imported or otherwise opaque: the tool name is all we can see
            self._add_tool(ToolSpec(name=node.id, source="imported" if self.r.is_imported(node.id) else ""))
            return
        if isinstance(node, ast.Attribute):
            self._add_tool(ToolSpec(name=node.attr))
            return
        if isinstance(node, ast.Call):
            if not self._tool_call(node, infer_confirm):
                self.dynamic("tool_definitions", node)
            return
        if isinstance(node, ast.Dict):
            self._tool_dict(node)
            return
        if isinstance(node, ast.Constant) and isinstance(node.value, str):
            self._add_tool(ToolSpec(name=node.value, source="builtin"))
            return
        self.dynamic("tool_definitions", node)

    def function_tool(self, fn_name: str, *, name: Optional[str] = None,
                      description: Optional[str] = None, confirm: Optional[bool] = None,
                      infer_confirm=None) -> None:
        fn = self.r.functions.get(fn_name)
        tool_name = name or fn_name
        desc = description if description is not None else self.r.function_docstring(fn_name)
        requires = bool(confirm) if confirm is not None else False
        # decorator overrides: @function_tool(name_override=..., needs_approval=True)
        if fn is not None:
            for dec in fn.decorator_list:
                if not isinstance(dec, ast.Call):
                    continue
                for kw in dec.keywords:
                    if kw.arg in ("name_override", "name") and name is None:
                        val, ok = self.r.resolve_str(kw.value)
                        if ok:
                            tool_name = val
                    elif kw.arg in ("description_override", "description") and description is None:
                        val, ok = self.r.resolve_str(kw.value)
                        if ok:
                            desc = val
                    elif kw.arg in _APPROVAL_KWARGS and confirm is None:
                        val = self.r.resolve(kw.value)
                        requires = val is True or (isinstance(val, str) and val.lower() == "always")
                if dec.args and isinstance(dec.args[0], ast.Constant) and isinstance(dec.args[0].value, str):
                    tool_name = dec.args[0].value  # @tool("name")
        if infer_confirm is not None and not requires:
            requires = bool(infer_confirm(tool_name))
        self._add_tool(ToolSpec(
            name=tool_name,
            description=desc or "",
            requires_confirmation=requires,
            parameters=self.r.function_signature(fn_name),
            source="function",
        ))
        self.register_function("tool", fn_name, label=tool_name)

    def _tool_call(self, call: ast.Call, infer_confirm=None, symbol: str = "") -> bool:
        """Interpret a Call inside a tools list. False = couldn't interpret."""
        t = _tail(call)
        if t in MCP_CTORS:
            self.add_mcp(self.mcp_from_call(call, symbol))
            return True
        if t == "HostedMCPTool":
            cfg = self.r.resolve(get_arg(call, 0, "tool_config"))
            if isinstance(cfg, dict):
                self.add_mcp(mcp_from_dict(cfg))
            else:
                self.add_mcp({"name": symbol or "hosted-mcp", "target": short_source(call, 60)})
                self.dynamic("mcp_servers", call)
            return True
        if t == "as_tool" and isinstance(call.func, ast.Attribute):
            name_val, ok = self.r.resolve_str(get_kwarg(call, "tool_name"))
            desc, _ = self.r.resolve_str(get_kwarg(call, "tool_description"))
            owner = _dotted_name(call.func.value) or "agent"
            self._add_tool(ToolSpec(name=name_val if ok else owner, description=desc or "",
                                    source="agent"))
            return True
        if t in {"AgentTool"}:
            inner = get_arg(call, 0, "agent")
            self._add_tool(ToolSpec(name=agent_label(inner, self.r) or "agent", source="agent"))
            return True
        if t in _FUNCTION_TOOL_WRAPPERS:
            fn_node = None
            for kw in ("func", "function", "fn", "coroutine", "callable"):
                fn_node = get_kwarg(call, kw)
                if fn_node is not None:
                    break
            if fn_node is None and call.args:
                fn_node = call.args[0]
            name_val, ok_name = self.r.resolve_str(get_kwarg(call, "name"))
            desc_val, ok_desc = self.r.resolve_str(get_kwarg(call, "description"))
            confirm = None
            for kw in _APPROVAL_KWARGS:
                node = get_kwarg(call, kw)
                if node is not None:
                    val = self.r.resolve(node)
                    confirm = val is True or (isinstance(val, str) and val.lower() == "always")
            if isinstance(fn_node, ast.Name) and fn_node.id in self.r.functions:
                self.function_tool(fn_node.id, name=name_val if ok_name else None,
                                   description=desc_val if ok_desc else None,
                                   confirm=confirm, infer_confirm=infer_confirm)
                return True
            if isinstance(fn_node, ast.Name):
                self._add_tool(ToolSpec(name=name_val if ok_name else fn_node.id,
                                        description=desc_val or "",
                                        requires_confirmation=bool(confirm), source="imported"))
                return True
            if ok_name:
                self._add_tool(ToolSpec(name=name_val, description=desc_val or "",
                                        requires_confirmation=bool(confirm)))
                return True
            return False
        if t and (t[0].isupper() or t.endswith(("_tool", "_tools", "Tool", "Tools", "Toolkit"))):
            # A built-in / library tool object: WebSearchTool(), DuckDuckGoTools() …
            self._add_tool(ToolSpec(name=t, source="builtin"))
            return True
        return False

    def _tool_dict(self, node: ast.AST) -> None:
        d = self.r.resolve(node)
        if not isinstance(d, dict):
            self.dynamic("tool_definitions", node)
            return
        kind = d.get("type") if isinstance(d.get("type"), str) else ""
        if kind == "mcp" or kind == "url" and d.get("url"):
            self.add_mcp(mcp_from_dict(d))
            return
        fn = d.get("function") if isinstance(d.get("function"), dict) else d
        name = fn.get("name")
        if not isinstance(name, str):
            if kind:  # hosted tool: {"type": "web_search"} / {"type": "code_interpreter"}
                self._add_tool(ToolSpec(name=kind, source="builtin"))
                return
            self.dynamic("tool_definitions", node)
            return
        desc = fn.get("description")
        params = fn.get("input_schema") or fn.get("parameters") or {}
        props = params.get("properties") if isinstance(params, dict) else None
        parameters = {}
        if isinstance(props, dict):
            for pname, spec in props.items():
                ptype = spec.get("type") if isinstance(spec, dict) else None
                parameters[str(pname)] = ptype if isinstance(ptype, str) else ""
        self._add_tool(ToolSpec(name=name, description=desc if isinstance(desc, str) else "",
                                parameters=parameters,
                                source="builtin" if kind and kind != "function" else ""))

    def _add_tool(self, spec: ToolSpec) -> None:
        n = self._tool_names.get(spec.name, 0)
        self._tool_names[spec.name] = n + 1
        if n:
            spec.name = f"{spec.name}#{n + 1}"
        self.snap.tools.append(spec)

    # ── MCP ─────────────────────────────────────────────────────────────

    def mcp_servers(self, node: Optional[ast.AST]) -> None:
        if node is None:
            return
        if isinstance(node, ast.Dict) or (isinstance(node, ast.Name) and isinstance(self.r.binding(node), ast.Dict)):
            # Claude Agent SDK: mcp_servers={"name": {"command": ...}}
            val = self.r.resolve(node)
            if isinstance(val, dict):
                for name, cfg in val.items():
                    entry = mcp_from_dict(cfg if isinstance(cfg, dict) else {})
                    entry["name"] = str(name)
                    self.add_mcp(entry)
                return
        elts = self.elements(node, "mcp_servers")
        if elts is None:
            return
        for elt in elts:
            target = elt
            symbol = ""
            if isinstance(elt, ast.Name):
                symbol = elt.id
                bound = self.r.binding(elt)
                if isinstance(bound, ast.Call):
                    self.r.consume(bound)
                    target = bound
            if isinstance(target, ast.Call):
                self.add_mcp(self.mcp_from_call(target, symbol))
            elif isinstance(target, ast.Dict):
                self.add_mcp(mcp_from_dict(self.r.resolve(target) or {}))
            elif symbol:
                self.add_mcp({"name": symbol})
            else:
                self.dynamic("mcp_servers", elt)

    def mcp_from_call(self, call: ast.Call, symbol: str = "") -> Dict[str, Any]:
        entry: Dict[str, Any] = {}
        name, ok = self.r.resolve_str(get_kwarg(call, "name"))
        if ok:
            entry["name"] = name
        params = None
        for kw in ("params", "connection_params", "server_params", "server_parameters"):
            params = get_kwarg(call, kw)
            if params is not None:
                break
        target_bits: List[str] = []
        sources = [call]
        if isinstance(params, ast.Call):
            sources.append(params)
            inner = get_kwarg(params, "server_params")
            if isinstance(inner, ast.Call):
                sources.append(inner)
        elif params is not None:
            val = self.r.resolve(params)
            if isinstance(val, dict):
                entry.update({k: v for k, v in mcp_from_dict(val).items() if k != "name"})
        for src in sources:
            for kw in ("command", "url", "args", "server_url"):
                node = get_kwarg(src, kw)
                if node is None:
                    continue
                val = self.r.resolve(node)
                if isinstance(val, list):
                    val = " ".join(str(v) for v in val if v is not UNRESOLVED)
                if isinstance(val, str):
                    target_bits.append(val)
            if src is call and call.args:
                val = self.r.resolve(call.args[0])
                if isinstance(val, str):
                    target_bits.append(val)
        if target_bits and "target" not in entry:
            entry["target"] = " ".join(target_bits)
        approval = None
        for kw in _APPROVAL_KWARGS:
            if get_kwarg(call, kw) is not None:
                approval = self.r.resolve(get_kwarg(call, kw))
        if approval is not None and approval is not UNRESOLVED:
            entry["require_approval"] = normalize_approval(approval)
        filt = get_kwarg(call, "tool_filter") or get_kwarg(call, "allowed_tools")
        if filt is not None:
            val = self.r.resolve(filt)
            if isinstance(val, list) and not _contains_unresolved(val):
                entry["allowed_tools"] = sorted(str(v) for v in val)
        if "name" not in entry:
            entry["name"] = symbol or entry.get("target", "") or _tail(call)
        return entry

    def add_mcp(self, entry: Dict[str, Any]) -> None:
        if entry:
            self.snap.mcp_servers.append(entry)

    # ── handoffs / sub-agents ───────────────────────────────────────────

    def handoffs(self, node: Optional[ast.AST]) -> None:
        elts = self.elements(node, "handoffs")
        if elts is None:
            return
        for elt in elts:
            label = agent_label(elt, self.r)
            if label is None:
                self.dynamic("handoffs", elt)
            else:
                self.snap.handoffs.append(label)

    # ── agent logic ─────────────────────────────────────────────────────

    def register_function(self, role: str, fn_name: str, label: Optional[str] = None) -> None:
        fn = self.r.functions.get(fn_name)
        if fn is None:
            return
        key = f"{role}:{label or fn_name}"
        self.snap.code_fingerprints[key] = {
            "role": role,
            "function": fn_name,
            "fp": self.r.function_fingerprint(fn_name),
            "line": first_line(fn),
        }

    def register_callables(self, role: str, node: Optional[ast.AST]) -> List[str]:
        """Register function references (single or list) under `role`."""
        if node is None:
            return []
        elts = [node]
        if isinstance(node, (ast.List, ast.Tuple)):
            elts = list(node.elts)
        names = []
        for elt in elts:
            if isinstance(elt, ast.Name):
                names.append(elt.id)
                if elt.id in self.r.functions:
                    self.register_function(role, elt.id)
            elif isinstance(elt, ast.Call):
                inner = elt.args[0] if elt.args else None
                if isinstance(inner, ast.Name):
                    names.append(inner.id)
                    if inner.id in self.r.functions:
                        self.register_function(role, inner.id)
        return names

    def decorated(self, owner: str) -> List[Tuple[str, ast.AST]]:
        """(decorator attr, function) for functions decorated with `@owner.<attr>`."""
        out = []
        for fn in self.r.functions.values():
            for dec in fn.decorator_list:
                target = dec.func if isinstance(dec, ast.Call) else dec
                name = _dotted_name(target) or ""
                if name.startswith(owner + ".") and name.count(".") == 1:
                    out.append((name.split(".", 1)[1], fn))
        out.sort(key=lambda t: first_line(t[1]))
        return out


# ── free helpers ────────────────────────────────────────────────────────────


def _tail(call: ast.Call) -> str:
    name = call_name(call) or ""
    return name.split(".")[-1]


def agent_label(node: Optional[ast.AST], resolver: SymbolResolver) -> Optional[str]:
    """Human name of an agent reference: its `name=` if defined here, else the symbol."""
    if node is None:
        return None
    if isinstance(node, ast.Constant) and isinstance(node.value, str):
        return node.value
    if isinstance(node, ast.Call):
        t = _tail(node)
        if t in {"handoff", "Handoff", "AgentTool"} or t.endswith("handoff"):
            inner = get_arg(node, 0, "agent")
            return agent_label(inner, resolver)
        name, ok = resolver.resolve_str(get_kwarg(node, "name"))
        if ok:
            return name
        return None
    if isinstance(node, ast.Name):
        bound = resolver.binding(node)
        if isinstance(bound, ast.Call):
            name, ok = resolver.resolve_str(get_kwarg(bound, "name"))
            if not ok and bound.args:
                name, ok = resolver.resolve_str(bound.args[0])
            if ok and name:
                return name
        return node.id
    if isinstance(node, ast.Attribute):
        return _dotted_name(node)
    return None


def class_fields(cls: ast.ClassDef) -> Dict[str, str]:
    """Field name -> annotation for a pydantic/dataclass/TypedDict class body."""
    fields: Dict[str, str] = {}
    for stmt in cls.body:
        if isinstance(stmt, ast.AnnAssign) and isinstance(stmt.target, ast.Name):
            fields[stmt.target.id] = short_source(stmt.annotation, 60)
    return fields


def schema_from_dict(val: Dict[str, Any]) -> Dict[str, Any]:
    """response_format / text.format dicts -> a comparable schema summary."""
    kind = val.get("type")
    if kind == "json_schema":
        js = val.get("json_schema") if isinstance(val.get("json_schema"), dict) else val
        schema = js.get("schema") if isinstance(js.get("schema"), dict) else {}
        props = schema.get("properties") if isinstance(schema.get("properties"), dict) else {}
        return {"type": "json_schema", "name": str(js.get("name", "")),
                "fields": {str(k): str((v or {}).get("type", "")) if isinstance(v, dict) else ""
                           for k, v in props.items()}}
    if kind in ("text", None) and not val.get("properties"):
        return {"type": "text"} if kind == "text" else {}
    if isinstance(kind, str):
        return {"type": kind}
    if isinstance(val.get("properties"), dict):
        return {"type": "json_schema",
                "fields": {str(k): str((v or {}).get("type", "")) if isinstance(v, dict) else ""
                           for k, v in val["properties"].items()}}
    return {}


def normalize_tool_choice(val: Any) -> str:
    """'auto' | 'none' | 'required' | 'tool:<name>' from any provider's spelling."""
    if isinstance(val, str):
        low = val.lower()
        if low == "any":
            return "required"
        if low in {"auto", "none", "required"}:
            return low
        return f"tool:{val}"
    if isinstance(val, dict):
        kind = val.get("type")
        if kind in {"auto", "none"}:
            return kind
        if kind in {"any", "required"}:
            return "required"
        name = val.get("name")
        fn = val.get("function")
        if isinstance(fn, dict):
            name = fn.get("name")
        if isinstance(name, str):
            return f"tool:{name}"
        if kind == "tool":
            return "tool:?"
    return ""


def normalize_approval(val: Any) -> str:
    """MCP / tool approval setting -> 'always' | 'never' | 'some'."""
    if val is True:
        return "always"
    if val is False:
        return "never"
    if isinstance(val, str):
        low = val.lower()
        return low if low in {"always", "never"} else low
    if isinstance(val, dict):
        if "never" in val and isinstance(val.get("never"), dict) and not val.get("always"):
            return "some"
        return "some"
    return str(val)


def mcp_from_dict(cfg: Dict[str, Any]) -> Dict[str, Any]:
    entry: Dict[str, Any] = {}
    for key in ("server_label", "name"):
        if isinstance(cfg.get(key), str):
            entry["name"] = cfg[key]
            break
    bits = []
    for key in ("command", "url", "server_url"):
        if isinstance(cfg.get(key), str):
            bits.append(cfg[key])
    args = cfg.get("args")
    if isinstance(args, list):
        bits.extend(str(a) for a in args if isinstance(a, (str, int, float)))
    if bits:
        entry["target"] = " ".join(bits)
    if "require_approval" in cfg:
        entry["require_approval"] = normalize_approval(cfg["require_approval"])
    allowed = cfg.get("allowed_tools")
    if isinstance(allowed, list):
        entry["allowed_tools"] = sorted(str(a) for a in allowed if isinstance(a, str))
    if "name" not in entry:
        entry["name"] = entry.get("target", "mcp")
    return entry


_SNAKE = re.compile(r"(?<!^)(?=[A-Z])")


def snake(name: str) -> str:
    return _SNAKE.sub("_", name).lower()
