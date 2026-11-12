"""Behavioral snapshot model + framework-adapter registry.

The extractor's whole job is to turn *agent code* (Google ADK, LangGraph,
a raw Anthropic/OpenAI call) into the same canonical dict shape that CBIA
already consumes for witch.yaml — so `analyze_behavioral_impact(old, new)`
works identically whether the behavioral surface was declared in YAML or
written in Python.

Canonical shape (subset of CONTEXT_SCHEMA that carries behavioral signal):

    {
      "version": "v0.0.0",
      "name": "<agent name>",
      "components": {
        "system_prompt": str,
        "model": str,
        "temperature": float,
        "max_tokens": int,
        "tool_definitions": [{"name", "description", "requires_confirmation"}],
        "guardrails": {"blocked_topics": [...], ...},
      },
      "metadata": {"source_framework", "source_file", "source_line",
                   "agent_symbol", "dynamic_fields": [...]},
    }
"""

from __future__ import annotations

import ast
from dataclasses import dataclass, field
from typing import Any, Callable, Dict, List, Optional


@dataclass
class ToolSpec:
    """A tool the agent can call, normalized to CBIA's tool_definitions shape.

    `parameters` is the tool's argument schema as the model sees it (names,
    annotations, defaults); `source` says where the tool comes from
    ("function", "builtin", "agent", "mcp"); `destructive` is an explicit
    override of the analyzer's name/description-based risk inference.
    """

    name: str
    description: str = ""
    requires_confirmation: bool = False
    parameters: Dict[str, Any] = field(default_factory=dict)
    source: str = ""
    destructive: Optional[bool] = None

    def to_dict(self) -> Dict[str, Any]:
        out: Dict[str, Any] = {
            "name": self.name,
            "description": self.description,
            "requires_confirmation": self.requires_confirmation,
        }
        if self.parameters:
            out["parameters"] = dict(self.parameters)
        if self.source:
            out["source"] = self.source
        if self.destructive is not None:
            out["destructive"] = self.destructive
        return out


@dataclass
class BehavioralSnapshot:
    """An agent's behavioral surface, extracted from code.

    `dynamic_fields` records anything the static extractor could not fully
    resolve (an f-string with runtime interpolation, a model name read from
    an env var, a tool list built in a loop). CBIA still runs on what *was*
    resolved; the field is surfaced so a reviewer knows the snapshot is
    partial rather than silently trusting a blank.
    """

    name: str
    system_prompt: str = ""
    model: str = ""
    temperature: Optional[float] = None
    max_tokens: Optional[int] = None
    tools: List[ToolSpec] = field(default_factory=list)
    blocked_topics: List[str] = field(default_factory=list)
    # Richer behavioral surface, mostly from declarative config files. CBIA
    # already scores each of these; they were simply never extracted before, so
    # a RAG / memory / guardrail / sampling change in a .yaml read as NO_CHANGE.
    rag_config: Dict[str, Any] = field(default_factory=dict)
    memory: Dict[str, Any] = field(default_factory=dict)
    guardrails: Dict[str, Any] = field(default_factory=dict)
    sampling: Dict[str, Any] = field(default_factory=dict)  # top_p, penalties, …
    # Control loop (v0.4): who the agent can hand work to, which MCP servers
    # it reaches, where a human must approve, how long it may run on its own,
    # how tools are chosen, what shape the output must take, how hard it
    # reasons, and other autonomy switches (delegation, code execution …).
    handoffs: List[str] = field(default_factory=list)
    mcp_servers: List[Dict[str, Any]] = field(default_factory=list)
    hitl: Dict[str, Any] = field(default_factory=dict)
    limits: Dict[str, Any] = field(default_factory=dict)
    tool_choice: str = ""
    output_schema: Dict[str, Any] = field(default_factory=dict)
    reasoning: Dict[str, Any] = field(default_factory=dict)
    autonomy: Dict[str, Any] = field(default_factory=dict)
    workflow: Dict[str, Any] = field(default_factory=dict)  # graph nodes/edges
    source_framework: str = ""
    source_file: str = ""
    source_line: int = 0
    agent_symbol: str = ""
    # "agent" | "task" | "model" | "prompt" | "graph" | "run" | "crew" | "config"
    kind: str = "agent"
    dynamic_fields: List[str] = field(default_factory=list)
    # field -> {"fp": fingerprint, "expr": short source} for every value the
    # extractor could not read; lets the diff tell "unreadable and changed"
    # from "unreadable but untouched".
    dynamic_exprs: Dict[str, Dict[str, str]] = field(default_factory=dict)
    # "tool:<name>" / "router:<name>" / … -> {"role", "fp", "line"}: identity
    # of agent logic (function bodies) registered with the agent.
    code_fingerprints: Dict[str, Dict[str, Any]] = field(default_factory=dict)

    def mark_dynamic(self, field_name: str, fingerprint: str = "", expr: str = "") -> None:
        """Record that `field_name` (or part of it) could not be read."""
        if field_name not in self.dynamic_fields:
            self.dynamic_fields.append(field_name)
        entry = self.dynamic_exprs.setdefault(field_name, {"fp": "", "expr": ""})
        if fingerprint:
            entry["fp"] = f"{entry['fp']}+{fingerprint}" if entry["fp"] else fingerprint
        if expr:
            entry["expr"] = f"{entry['expr']}, {expr}" if entry["expr"] else expr

    def to_context_dict(self) -> Dict[str, Any]:
        """Emit the canonical dict CBIA's analyze_behavioral_impact expects."""
        components: Dict[str, Any] = {
            "system_prompt": self.system_prompt,
            "model": self.model,
        }
        if self.temperature is not None:
            components["temperature"] = self.temperature
        if self.max_tokens is not None:
            components["max_tokens"] = self.max_tokens
        if self.tools:
            components["tool_definitions"] = [t.to_dict() for t in self.tools]

        # guardrails: prefer the full extracted dict, fall back to blocked_topics
        guardrails = dict(self.guardrails) if self.guardrails else {}
        if self.blocked_topics and "blocked_topics" not in guardrails:
            guardrails["blocked_topics"] = list(self.blocked_topics)
        if guardrails:
            components["guardrails"] = guardrails

        if self.rag_config:
            components["rag_config"] = dict(self.rag_config)
        if self.memory:
            components["memory"] = dict(self.memory)
        # sampling params (top_p, frequency_penalty, …) live at the top of
        # components so CBIA's Tier-1 sampling analyzer can diff them.
        for k, v in self.sampling.items():
            components[k] = v

        if self.handoffs:
            components["handoffs"] = sorted(self.handoffs)
        if self.mcp_servers:
            components["mcp_servers"] = [dict(m) for m in self.mcp_servers]
        for key in ("hitl", "limits", "output_schema", "reasoning", "autonomy", "workflow"):
            val = getattr(self, key)
            if val:
                components[key] = dict(val)
        if self.tool_choice:
            components["tool_choice"] = self.tool_choice

        return {
            "version": "v0.0.0",
            "name": self.name,
            "components": components,
            "metadata": {
                "source_framework": self.source_framework,
                "source_file": self.source_file,
                "source_line": self.source_line,
                "agent_symbol": self.agent_symbol,
                "kind": self.kind,
                "dynamic_fields": list(self.dynamic_fields),
            },
        }


class FrameworkAdapter:
    """Base class for framework-specific extraction.

    An adapter recognizes the constructor call(s) that declare an agent in a
    given framework and maps their keyword arguments onto a BehavioralSnapshot.
    Adapters are static: they read the AST and never import or execute the
    target code, so `witch scan` is safe to run in CI on untrusted diffs.
    """

    #: short id used in metadata + the --framework flag (e.g. "adk")
    name: str = ""
    #: other --framework values that select this adapter (e.g. "langgraph")
    aliases: tuple = ()

    def matches(self, call: ast.Call, resolver: "SymbolResolver") -> bool:
        """Return True if this Call node constructs an agent this adapter owns."""
        raise NotImplementedError

    def extract(
        self,
        call: ast.Call,
        assigned_to: Optional[str],
        resolver: "SymbolResolver",
    ) -> Optional[BehavioralSnapshot]:
        """Build a snapshot from a matched constructor call."""
        raise NotImplementedError


# ── adapter registry ────────────────────────────────────────────────────────

_ADAPTERS: List[FrameworkAdapter] = []


def register_adapter(adapter_cls):
    """Class decorator: instantiate the adapter and add it to the registry.

    Returns the class unchanged so the decorated name still refers to the
    class, while the registry holds a ready-to-use instance.
    """
    _ADAPTERS.append(adapter_cls())
    return adapter_cls


def get_adapters(framework: Optional[str] = None) -> List[FrameworkAdapter]:
    """All registered adapters, or just the one(s) named / aliased `framework`."""
    if framework is None:
        return list(_ADAPTERS)
    return [a for a in _ADAPTERS if a.name == framework or framework in a.aliases]


def adapter_names() -> List[str]:
    return [a.name for a in _ADAPTERS]


# Forward reference for type checkers; real class lives in ast_utils.
if False:  # pragma: no cover
    from ctxwitch.extract.ast_utils import SymbolResolver
