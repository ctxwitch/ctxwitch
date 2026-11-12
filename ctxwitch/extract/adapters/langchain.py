"""LangChain + LangGraph adapters.

Agents:
    create_react_agent(model, tools, prompt=..., response_format=...,
                       interrupt_before=["tools"], checkpointer=...)   # langgraph.prebuilt
    create_agent(model, tools, system_prompt=..., middleware=[
        HumanInTheLoopMiddleware(interrupt_on={"send_email": True})])  # langchain v1
    create_tool_calling_agent(llm, tools, prompt)                      # classic
    AgentExecutor(agent=..., tools=..., max_iterations=15)

Prompts (each its own "prompt" snapshot unless an agent above consumes it):
    ChatPromptTemplate.from_messages([("system", "..."), ("human", "{q}")])
    PromptTemplate.from_template("..."), SystemMessage(content="...")

Chat models ("model" snapshot unless consumed by an agent):
    ChatOpenAI(model="gpt-4o", temperature=0), ChatAnthropic(...), init_chat_model(...)
    llm.bind_tools(tools, tool_choice="any"), llm.with_structured_output(Schema)

LangGraph graphs and runs:
    builder = StateGraph(State); builder.add_node("review", review)
    builder.add_conditional_edges("review", route, [...])
    graph = builder.compile(checkpointer=memory, interrupt_before=["send_email"])
    graph.invoke(state, config={"recursion_limit": 50})

Graph node and router functions are registered agent logic; `interrupt()`
calls inside node functions count as human-in-the-loop gates.
"""

from __future__ import annotations

import ast
from typing import List, Optional

from ctxwitch.extract.adapters._common import MODEL_CTORS, Reader
from ctxwitch.extract.ast_utils import (
    SymbolResolver,
    _dotted_name,
    first_line,
    get_arg,
    get_kwarg,
    short_source,
)
from ctxwitch.extract.base import BehavioralSnapshot, FrameworkAdapter, register_adapter
from ctxwitch.extract.frameworks import call_framework, name_framework, tail

_LC = {"langchain", "langgraph"}
_AGENT_FACTORIES = {"create_react_agent", "create_agent", "create_tool_calling_agent",
                    "create_openai_tools_agent", "create_openai_functions_agent",
                    "create_structured_chat_agent", "create_json_chat_agent",
                    "create_xml_agent", "create_supervisor", "create_swarm"}
_PROMPT_CTORS = {"from_messages", "from_template", "SystemMessage",
                 "SystemMessagePromptTemplate", "PromptTemplate", "ChatPromptTemplate"}
_RUN_METHODS = {"invoke", "ainvoke", "stream", "astream", "batch", "abatch",
                "stream_events", "astream_events"}
_LIMIT_MIDDLEWARE = {"ModelCallLimitMiddleware": "model_call_limit",
                     "ToolCallLimitMiddleware": "tool_call_limit"}


def _is_lc(call: ast.Call, resolver: SymbolResolver) -> bool:
    fw = call_framework(call, resolver)
    if fw in _LC:
        return True
    if fw is not None:
        return False
    head = _dotted_name(call.func) or ""
    head = head.split(".")[0]
    return not resolver.is_imported(head)


@register_adapter
class LangChainAdapter(FrameworkAdapter):
    """Agent factories, AgentExecutor and prompt templates."""

    name = "langchain"
    aliases = ("langgraph",)

    def matches(self, call: ast.Call, resolver: SymbolResolver) -> bool:
        t = tail(call)
        if t in _AGENT_FACTORIES or t == "AgentExecutor":
            return _is_lc(call, resolver)
        if t in _PROMPT_CTORS:
            if t in {"from_messages", "from_template"}:
                owner = _dotted_name(call.func.value) if isinstance(call.func, ast.Attribute) else ""
                if not owner or owner.split(".")[-1] not in {
                    "ChatPromptTemplate", "PromptTemplate", "SystemMessagePromptTemplate"
                }:
                    return False
                return resolve_framework_owner(call, resolver)
            return _is_lc(call, resolver)
        return False

    def extract(self, call: ast.Call, assigned_to: Optional[str],
                resolver: SymbolResolver) -> Optional[BehavioralSnapshot]:
        t = tail(call)
        fw = "langgraph" if call_framework(call, resolver) == "langgraph" else "langchain"
        snap = BehavioralSnapshot(
            name=assigned_to or t,
            source_framework=fw,
            source_file=resolver.source_file,
            source_line=first_line(call),
            agent_symbol=assigned_to or "",
        )
        rd = Reader(snap, resolver)
        if t in _PROMPT_CTORS:
            snap.kind = "prompt"
            rd.add_prompt(prompt_text(call, rd, resolver))
            rd.finish_prompt()
            return snap
        if t == "AgentExecutor":
            self._executor(call, rd, snap, resolver)
            return snap

        name_val, ok = resolver.resolve_str(get_kwarg(call, "name"))
        if ok:
            snap.name = name_val
        prompt = (get_kwarg(call, "prompt") or get_kwarg(call, "system_prompt")
                  or get_kwarg(call, "state_modifier") or get_kwarg(call, "messages_modifier"))
        if prompt is None and len(call.args) >= 3:
            prompt = call.args[2]  # create_tool_calling_agent(llm, tools, prompt) and kin
        if prompt is not None:
            rd.add_prompt(prompt_value(prompt, rd, resolver))
            rd.finish_prompt()

        rd.model(get_arg(call, 0, "model") or get_kwarg(call, "llm"))
        rd.tools(get_arg(call, 1, "tools"))
        rd.output_schema(get_kwarg(call, "response_format"))
        for key in ("interrupt_before", "interrupt_after"):
            nodes = rd.elements(get_kwarg(call, key), "hitl")
            if nodes is not None:
                snap.hitl[key] = sorted(str(resolver.resolve(n)) for n in nodes)
        if get_kwarg(call, "checkpointer") is not None:
            snap.autonomy["checkpointer"] = True
        rd.handoffs(get_kwarg(call, "agents"))  # create_supervisor / create_swarm

        mw = rd.elements(get_kwarg(call, "middleware"), "hitl")
        for elt in mw or []:
            target = resolver.binding(elt) if isinstance(elt, ast.Name) else elt
            if not isinstance(target, ast.Call):
                rd.dynamic("hitl", elt)
                continue
            mt = tail(target)
            if mt == "HumanInTheLoopMiddleware":
                cfg = resolver.resolve(get_arg(target, 0, "interrupt_on"))
                if isinstance(cfg, dict):
                    gated = sorted(str(k) for k, v in cfg.items() if v not in (False, None))
                    snap.hitl["approval_tools"] = sorted(set(snap.hitl.get("approval_tools", [])) | set(gated))
                else:
                    rd.dynamic("hitl", target)
            elif mt in _LIMIT_MIDDLEWARE:
                for kw in ("run_limit", "thread_limit"):
                    rd.limit(f"{_LIMIT_MIDDLEWARE[mt]}.{kw}", get_kwarg(target, kw))
            else:
                snap.guardrails.setdefault("middleware", []).append(mt)
        if "middleware" in snap.guardrails:
            snap.guardrails["middleware"] = sorted(snap.guardrails["middleware"])
        return snap

    def _executor(self, call, rd: Reader, snap: BehavioralSnapshot, resolver) -> None:
        agent = get_kwarg(call, "agent")
        if isinstance(agent, ast.Name):
            snap.workflow["agent"] = agent.id
        rd.tools(get_kwarg(call, "tools"))
        for key in ("max_iterations", "max_execution_time"):
            rd.limit(key, get_kwarg(call, key))
        stop = resolver.resolve(get_kwarg(call, "early_stopping_method"))
        if isinstance(stop, str):
            snap.autonomy["early_stopping_method"] = stop
        hpe = get_kwarg(call, "handle_parsing_errors")
        if hpe is not None:
            val = resolver.resolve(hpe)
            snap.autonomy["handle_parsing_errors"] = val if isinstance(val, (bool, str)) else "custom"


def resolve_framework_owner(call: ast.Call, resolver: SymbolResolver) -> bool:
    """ChatPromptTemplate.from_messages: check where ChatPromptTemplate came from."""
    owner = call.func.value if isinstance(call.func, ast.Attribute) else None
    head = owner
    while isinstance(head, ast.Attribute):
        head = head.value
    if not isinstance(head, ast.Name):
        return False
    if not resolver.is_imported(head.id):
        return True
    return name_framework(head.id, resolver) in _LC


def prompt_value(node: ast.AST, rd: Reader, resolver: SymbolResolver) -> Optional[str]:
    """An agent's `prompt=`: str, SystemMessage, a template, or a name bound to one."""
    target = node
    if isinstance(node, ast.Name):
        bound = resolver.binding(node)
        if isinstance(bound, ast.Call) and tail(bound) in _PROMPT_CTORS:
            target = bound
    if isinstance(target, ast.Call) and tail(target) in _PROMPT_CTORS:
        resolver.consume(target)
        return prompt_text(target, rd, resolver)
    return rd.text(node)


def prompt_text(call: ast.Call, rd: Reader, resolver: SymbolResolver) -> Optional[str]:
    """System text of a prompt-template or SystemMessage call."""
    t = tail(call)
    if t == "SystemMessage":
        return rd.text(get_arg(call, 0, "content"))
    if t == "from_template" or t == "PromptTemplate":
        return rd.text(get_arg(call, 0, "template"))
    # from_messages([...]) / ChatPromptTemplate([...])
    msgs = get_arg(call, 0, "messages")
    elts = rd.elements(msgs, "system_prompt")
    if elts is None:
        return None
    parts: List[str] = []
    for elt in elts:
        if isinstance(elt, ast.Tuple) and len(elt.elts) == 2:
            role = resolver.resolve(elt.elts[0])
            if role in ("system", "developer"):
                text = rd.text(elt.elts[1])
                if text:
                    parts.append(text)
        elif isinstance(elt, ast.Call) and tail(elt) in {"SystemMessage", "from_template"}:
            owner = _dotted_name(elt.func) or ""
            if tail(elt) == "from_template" and "SystemMessagePromptTemplate" not in owner:
                continue
            resolver.consume(elt)
            text = rd.text(get_arg(elt, 0, "content" if tail(elt) == "SystemMessage" else "template"))
            if text:
                parts.append(text)
        elif isinstance(elt, ast.Name):
            bound = resolver.binding(elt)
            if isinstance(bound, ast.Call) and tail(bound) == "SystemMessage":
                resolver.consume(bound)
                text = rd.text(get_arg(bound, 0, "content"))
                if text:
                    parts.append(text)
    return "\n\n".join(parts) if parts else None


@register_adapter
class ChatModelAdapter(FrameworkAdapter):
    """Standalone chat-model objects and `.bind_tools` / `.with_structured_output`."""

    name = "chat-model"
    aliases = ("langchain", "langgraph")

    def matches(self, call: ast.Call, resolver: SymbolResolver) -> bool:
        t = tail(call)
        if t in MODEL_CTORS:
            fw = call_framework(call, resolver)
            if fw is not None:
                return True
            head = (_dotted_name(call.func) or "").split(".")[0]
            return not resolver.is_imported(head) and t.startswith("Chat")
        if t in {"bind_tools", "with_structured_output"} and isinstance(call.func, ast.Attribute):
            return bool(call.args or call.keywords)
        return False

    def extract(self, call: ast.Call, assigned_to: Optional[str],
                resolver: SymbolResolver) -> Optional[BehavioralSnapshot]:
        t = tail(call)
        fw = call_framework(call, resolver) or "langchain"
        snap = BehavioralSnapshot(
            name=assigned_to or t,
            source_framework=fw,
            source_file=resolver.source_file,
            source_line=first_line(call),
            agent_symbol=assigned_to or "",
            kind="model",
        )
        rd = Reader(snap, resolver)
        if t == "bind_tools":
            rd.tools(get_arg(call, 0, "tools"))
            rd.tool_choice(get_kwarg(call, "tool_choice"))
            snap.name = assigned_to or f"{short_source(call.func.value, 30)}.bind_tools"
        elif t == "with_structured_output":
            rd.output_schema(get_arg(call, 0, "schema"))
            snap.name = assigned_to or f"{short_source(call.func.value, 30)}.with_structured_output"
        else:
            rd.model_ctor(call)
        return snap


@register_adapter
class LangGraphAdapter(FrameworkAdapter):
    """StateGraph(...).compile(...) graphs and invoke(config={"recursion_limit"})."""

    name = "langgraph"
    aliases = ("langchain",)

    def matches(self, call: ast.Call, resolver: SymbolResolver) -> bool:
        if not isinstance(call.func, ast.Attribute):
            return False
        t = call.func.attr
        if t == "compile":
            return self._builder_name(call, resolver) is not None
        if t in _RUN_METHODS:
            cfg = resolver.resolve(get_kwarg(call, "config"))
            return isinstance(cfg, dict) and "recursion_limit" in cfg
        if t == "with_config":
            if get_kwarg(call, "recursion_limit") is not None:
                return True
            cfg = resolver.resolve(get_arg(call, 0, "config"))
            return isinstance(cfg, dict) and "recursion_limit" in cfg
        return False

    def _builder_name(self, call: ast.Call, resolver: SymbolResolver) -> Optional[str]:
        owner = call.func.value
        if isinstance(owner, ast.Call) and tail(owner) in {"StateGraph", "Graph", "MessageGraph"}:
            return "<inline>"
        if isinstance(owner, ast.Name):
            bound = resolver.binding(owner)
            if isinstance(bound, ast.Call) and tail(bound) in {"StateGraph", "Graph", "MessageGraph"}:
                return owner.id
        return None

    def extract(self, call: ast.Call, assigned_to: Optional[str],
                resolver: SymbolResolver) -> Optional[BehavioralSnapshot]:
        snap = BehavioralSnapshot(
            name=assigned_to or "graph",
            source_framework="langgraph",
            source_file=resolver.source_file,
            source_line=first_line(call),
            agent_symbol=assigned_to or "",
        )
        rd = Reader(snap, resolver)
        t = call.func.attr
        if t != "compile":
            snap.kind = "run"
            snap.name = f"{short_source(call.func.value, 30)}.{t}"
            if t == "with_config" and get_kwarg(call, "recursion_limit") is not None:
                rd.limit("recursion_limit", get_kwarg(call, "recursion_limit"))
            else:
                cfg_node = get_kwarg(call, "config") if t != "with_config" else get_arg(call, 0, "config")
                cfg = resolver.resolve(cfg_node)
                if isinstance(cfg, dict):
                    lim = cfg.get("recursion_limit")
                    if isinstance(lim, (int, float)) and not isinstance(lim, bool):
                        snap.limits["recursion_limit"] = lim
                    else:
                        rd.dynamic("limits", cfg_node)
            return snap

        snap.kind = "graph"
        builder = self._builder_name(call, resolver) or ""
        for key in ("interrupt_before", "interrupt_after"):
            node = get_kwarg(call, key)
            if node is None:
                continue
            val = resolver.resolve(node)
            if val == "*":
                snap.hitl[key] = ["*"]
                continue
            elts = rd.elements(node, "hitl")
            if elts is not None:
                snap.hitl[key] = sorted(str(resolver.resolve(e)) for e in elts)
        if get_kwarg(call, "checkpointer") is not None:
            snap.autonomy["checkpointer"] = True

        nodes, edges, interrupts = [], [], []
        for sub in ast.walk(resolver.module):
            if not (isinstance(sub, ast.Call) and isinstance(sub.func, ast.Attribute)):
                continue
            if not (isinstance(sub.func.value, ast.Name) and sub.func.value.id == builder):
                continue
            method = sub.func.attr
            if method == "add_node":
                name_node, fn_node = (sub.args + [None, None])[:2]
                if fn_node is None and isinstance(name_node, ast.Name):
                    node_name, fn_node = name_node.id, name_node
                else:
                    node_name = resolver.resolve(name_node)
                    node_name = node_name if isinstance(node_name, str) else short_source(name_node)
                nodes.append(node_name)
                if isinstance(fn_node, ast.Name) and fn_node.id in resolver.functions:
                    rd.register_function("node", fn_node.id, label=node_name)
                    if _calls_interrupt(resolver.functions[fn_node.id]):
                        interrupts.append(node_name)
            elif method == "add_edge" and len(sub.args) >= 2:
                a, b = (resolver.resolve(x) for x in sub.args[:2])
                edges.append(f"{_node_label(a, sub.args[0])}->{_node_label(b, sub.args[1])}")
            elif method == "add_conditional_edges" and len(sub.args) >= 2:
                src = resolver.resolve(sub.args[0])
                src_label = _node_label(src, sub.args[0])
                router = sub.args[1]
                if isinstance(router, ast.Name):
                    rd.register_function("router", router.id, label=f"{src_label}:{router.id}")
                targets = sub.args[2] if len(sub.args) > 2 else get_kwarg(sub, "path_map")
                val = resolver.resolve(targets) if targets is not None else None
                if isinstance(val, dict):
                    dests = sorted(str(v) for v in val.values())
                elif isinstance(val, list):
                    dests = sorted(str(v) for v in val)
                else:
                    dests = ["?"]
                edges.append(f"{src_label}->?{{{','.join(dests)}}}")
            elif method in {"set_entry_point", "set_finish_point"} and sub.args:
                val = resolver.resolve(sub.args[0])
                edges.append(f"{method}:{_node_label(val, sub.args[0])}")
        if nodes:
            snap.workflow["nodes"] = sorted(nodes)
        if edges:
            snap.workflow["edges"] = sorted(edges)
        if interrupts:
            snap.hitl["interrupt_calls"] = sorted(interrupts)
        return snap


def _node_label(val, node) -> str:
    if isinstance(val, str):
        return val
    return short_source(node, 30)


def _calls_interrupt(fn: ast.AST) -> bool:
    for sub in ast.walk(fn):
        if isinstance(sub, ast.Call) and (_dotted_name(sub.func) or "").split(".")[-1] == "interrupt":
            return True
    return False

