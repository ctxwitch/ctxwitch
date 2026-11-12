"""Which agent framework a call belongs to — decided from the file's imports.

v0.3.4 matched constructors by their bare name, so every `Agent(...)` went to
the Google ADK adapter, which only reads `instruction=`; an OpenAI Agents SDK,
PydanticAI, CrewAI or Agno agent then extracted as an empty prompt and every
prompt change read as No Change. Here the callee is traced back through the
module's imports (`from agents import Agent` -> "agents.Agent") and mapped to a
framework id, so each adapter claims only its own calls.

When the callee isn't imported at all (a snippet, a star import, a factory in
another module), `guess_from_kwargs` falls back on the keyword arguments that
are unique to each framework's constructor.
"""

from __future__ import annotations

import ast
from typing import Iterable, Optional, Set

from ctxwitch.extract.ast_utils import SymbolResolver

# (module prefix, framework id) — longest/most specific prefixes first.
_PREFIXES = (
    ("google.adk", "adk"),
    ("google.genai", "google-genai"),
    ("google.generativeai", "google-genai"),
    ("pydantic_ai", "pydantic-ai"),
    ("crewai", "crewai"),
    ("agno", "agno"),
    ("phi", "agno"),  # Agno's previous package name (phidata)
    ("autogen_agentchat", "autogen"),
    ("autogen_ext", "autogen"),
    ("autogen_core", "autogen"),
    ("autogen", "autogen"),
    ("ag2", "autogen"),
    ("langgraph", "langgraph"),
    ("langchain", "langchain"),          # langchain, langchain_core, langchain_openai …
    ("claude_agent_sdk", "claude-agent-sdk"),
    ("claude_code_sdk", "claude-agent-sdk"),
    ("openai", "openai"),
    ("anthropic", "anthropic"),
    ("litellm", "litellm"),
    ("agents", "openai-agents"),          # the OpenAI Agents SDK installs as `agents`
)

# OpenAI Agents SDK public submodules (anything else under a local `agents`
# package is more likely the user's own code than the SDK).
_OPENAI_AGENTS_SUBMODULES = {"mcp", "extensions", "models", "tool", "handoffs",
                             "guardrail", "agent", "run", "model_settings", "realtime",
                             "voice", "tracing", "items", "result", "exceptions"}


def framework_of_module(qualname: str) -> Optional[str]:
    """Map a dotted origin like 'crewai.Agent' to a framework id."""
    if not qualname or qualname.startswith("."):
        return None
    for prefix, fw in _PREFIXES:
        if qualname == prefix or qualname.startswith(prefix + ".") or (
            prefix == "langchain" and qualname.startswith("langchain_")
        ):
            if fw == "openai-agents":
                parts = qualname.split(".")
                if len(parts) > 2 and parts[1] not in _OPENAI_AGENTS_SUBMODULES:
                    return None
            return fw
    return None


def call_framework(call: ast.Call, resolver: SymbolResolver) -> Optional[str]:
    """Framework of the callee, if its head name is imported in this file."""
    qual = resolver.qualname(call.func)
    if not qual:
        return None
    head = _head(call.func)
    if head is None or not resolver.is_imported(head):
        return None
    return framework_of_module(qual)


def name_framework(name: str, resolver: SymbolResolver) -> Optional[str]:
    """Framework a local name was imported from (None if not imported)."""
    origin = resolver.imports.get(name)
    return framework_of_module(origin) if origin else None


def file_frameworks(resolver: SymbolResolver) -> Set[str]:
    out: Set[str] = set()
    for origin in resolver.imports.values():
        fw = framework_of_module(origin)
        if fw:
            out.add(fw)
    return out


def guess_from_kwargs(call: ast.Call) -> Optional[str]:
    """Best guess for an un-imported `Agent(...)` from its keyword arguments."""
    kws = {kw.arg for kw in call.keywords if kw.arg}
    if kws & {"role", "goal", "backstory", "allow_delegation", "max_iter"}:
        return "crewai"
    if kws & {"system_prompt", "result_type", "deps_type", "output_retries"}:
        return "pydantic-ai"
    if kws & {"handoffs", "handoff_description", "model_settings", "output_type",
              "tool_use_behavior", "input_guardrails", "output_guardrails"}:
        return "openai-agents"
    if kws & {"system_message", "model_client", "llm_config", "human_input_mode"}:
        return "autogen"
    if kws & {"instruction", "sub_agents", "generate_content_config", "global_instruction",
              "before_tool_callback", "output_key"}:
        return "adk"
    if kws & {"show_tool_calls", "markdown", "add_history_to_messages", "tool_call_limit",
              "expected_output", "additional_context"}:
        return "agno"
    if "instructions" in kws:
        # instructions= alone: OpenAI Agents (str) vs Agno (often a list) vs
        # PydanticAI. The OpenAI Agents SDK is the most common bare spelling.
        return "openai-agents"
    return None


def resolve_framework(call: ast.Call, resolver: SymbolResolver) -> Optional[str]:
    """Imported framework of the callee, else a kwargs-based guess."""
    fw = call_framework(call, resolver)
    if fw is not None:
        return fw
    head = _head(call.func)
    if head is not None and resolver.is_imported(head):
        return None  # imported from somewhere we don't know: not ours to guess
    return guess_from_kwargs(call)


def tail(call: ast.Call) -> str:
    func = call.func
    if isinstance(func, ast.Subscript):  # Agent[Ctx](...)
        func = func.value
    if isinstance(func, ast.Name):
        return func.id
    if isinstance(func, ast.Attribute):
        return func.attr
    return ""


def any_tail(call: ast.Call, names: Iterable[str]) -> bool:
    return tail(call) in set(names)


def _head(node: ast.AST) -> Optional[str]:
    while isinstance(node, (ast.Attribute, ast.Subscript)):
        node = node.value
    if isinstance(node, ast.Call):
        return _head(node.func)
    return node.id if isinstance(node, ast.Name) else None
