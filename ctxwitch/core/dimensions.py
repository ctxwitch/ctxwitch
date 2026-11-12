"""Behavioral dimensions model for AI context analysis.

Defines the 12 behavioral dimensions that fully characterize an AI agent's
behavior surface. Every context change is mapped to one or more dimensions
with a severity level and impact description.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from enum import IntEnum, Enum
from typing import Any, Dict, List, Optional


class Severity(IntEnum):
    NO_CHANGE = 0
    COSMETIC = 1
    MINOR = 2
    SIGNIFICANT = 3
    BREAKING = 4

    @property
    def label(self) -> str:
        return self.name.replace("_", " ").title()

    @property
    def color(self) -> str:
        return {
            0: "dim",
            1: "dim",
            2: "yellow",
            3: "bold yellow",
            4: "bold red",
        }[self.value]


class Dimension(str, Enum):
    TONE = "tone"
    PERSONA = "persona"
    TASK_SCOPE = "task_scope"
    CONSTRAINTS = "constraints"
    OUTPUT_FORMAT = "output_format"
    SAFETY = "safety"
    KNOWLEDGE_SCOPE = "knowledge_scope"
    AUTONOMY = "autonomy"
    ERROR_HANDLING = "error_handling"
    TOOLS_CAPABILITY = "tools_capability"
    MEMORY_POLICY = "memory_policy"
    INTERACTION_STYLE = "interaction_style"

    @property
    def display_name(self) -> str:
        return self.value.replace("_", " ").title()


DIMENSION_DESCRIPTIONS: Dict[Dimension, str] = {
    Dimension.TONE: "Formal/informal, empathetic/strict, friendly/authoritative",
    Dimension.PERSONA: "The role or identity the agent assumes",
    Dimension.TASK_SCOPE: "What the agent is asked to do — broader or narrower",
    Dimension.CONSTRAINTS: "What the agent must/must not do — rules and boundaries",
    Dimension.OUTPUT_FORMAT: "How output is structured — JSON, markdown, length, style",
    Dimension.SAFETY: "Guardrails, content filters, blocked topics, refusal behavior",
    Dimension.KNOWLEDGE_SCOPE: "What information the agent can access — RAG, tools, memory",
    Dimension.AUTONOMY: "How much the agent decides on its own vs. escalating",
    Dimension.ERROR_HANDLING: "How the agent responds to unclear input or failures",
    Dimension.TOOLS_CAPABILITY: "Which tools the agent can call and how",
    Dimension.MEMORY_POLICY: "What the agent remembers across sessions",
    Dimension.INTERACTION_STYLE: "Turn-taking, proactivity, verbosity, question-asking",
}


@dataclass
class DimensionImpact:
    """Impact of a change on a single behavioral dimension."""

    dimension: Dimension
    severity: Severity
    reason: str
    old_signal: str = ""
    new_signal: str = ""
    confidence: float = 1.0

    @property
    def is_changed(self) -> bool:
        return self.severity > Severity.NO_CHANGE


@dataclass
class UnresolvedChange:
    """A behavior-bearing field that changed but could not be read statically.

    Static extraction can't evaluate a prompt loaded from a file at runtime, a
    model name taken from settings, a tool list built by a function, or the
    body of a function registered as a tool. When such a field *changed*
    between the two versions, the analyzer can't score it — and it must not
    pretend nothing happened. Each entry says what changed, which behavioral
    dimensions it can touch (empty when it could touch any), and why it
    couldn't be read. It never carries a severity: severities are only given
    to changes the analyzer actually read.

    kind:
        "dynamic_value"  the field's value is computed at runtime
                         (call, attribute, env var, import, f-string part)
        "code_change"    the body of agent logic changed (a function
                         registered as a tool, router, graph node, guardrail
                         or callback, or a helper it calls)
    """

    field: str
    reason: str
    dimensions: List[Dimension] = field(default_factory=list)
    kind: str = "dynamic_value"
    agent: str = ""
    old_expr: str = ""
    new_expr: str = ""

    def to_dict(self) -> Dict[str, Any]:
        return {
            "field": self.field,
            "kind": self.kind,
            "agent": self.agent,
            "dimensions": [d.value for d in self.dimensions],
            "reason": self.reason,
            "old": self.old_expr,
            "new": self.new_expr,
        }


@dataclass
class BehavioralReport:
    """Full behavioral impact report across all dimensions.

    `compound_severity` scores only what the analyzer could read. When a
    changed field could not be read (see UnresolvedChange), it is listed in
    `unresolved` and `unreadable` is True — independent of the severity, so a
    report can be NO_CHANGE *and* unreadable ("nothing readable changed, but
    something we couldn't read did").
    """

    impacts: List[DimensionImpact] = field(default_factory=list)
    compound_severity: Severity = Severity.NO_CHANGE
    summary: str = ""
    details: List[str] = field(default_factory=list)
    unresolved: List[UnresolvedChange] = field(default_factory=list)

    @property
    def unreadable(self) -> bool:
        """True when a changed behavior-bearing field couldn't be read."""
        return bool(self.unresolved)

    @property
    def unreadable_fields(self) -> List[str]:
        out: List[str] = []
        for u in self.unresolved:
            if u.field not in out:
                out.append(u.field)
        return out

    @property
    def unreadable_dimensions(self) -> List[Dimension]:
        out: List[Dimension] = []
        for u in self.unresolved:
            for d in u.dimensions:
                if d not in out:
                    out.append(d)
        return out

    @property
    def unreadable_reason(self) -> str:
        """One human-readable sentence per unresolved field ('' if none)."""
        return " ".join(u.reason for u in self.unresolved)

    @property
    def status(self) -> str:
        """Coarse read status for consumers that want one label.

        "no_change"            nothing changed that the analyzer could see
        "changed"              readable changes only
        "couldnt_read"         no readable change, but a changed field was
                               unreadable
        "changed+couldnt_read" both
        Severity semantics are untouched; this is an additional view.
        """
        changed = self.compound_severity > Severity.NO_CHANGE
        if self.unresolved:
            return "changed+couldnt_read" if changed else "couldnt_read"
        return "changed" if changed else "no_change"

    def attach_unresolved(self, items: List["UnresolvedChange"]) -> None:
        """Record couldn't-read entries and refresh summary/details."""
        for item in items:
            self.unresolved.append(item)
            label = f"[{item.agent}] " if item.agent else ""
            self.details.append(f"[Couldn't read] {label}{item.field}: {item.reason}")
        self.compute_compound_severity()

    @property
    def changed_dimensions(self) -> List[DimensionImpact]:
        return [i for i in self.impacts if i.is_changed]

    @property
    def breaking_changes(self) -> List[DimensionImpact]:
        return [i for i in self.impacts if i.severity == Severity.BREAKING]

    @property
    def significant_changes(self) -> List[DimensionImpact]:
        return [i for i in self.impacts if i.severity >= Severity.SIGNIFICANT]

    def compute_compound_severity(self) -> None:
        """Compute compound severity from individual dimension impacts.

        Compound severity accounts for interaction effects:
        multiple SIGNIFICANT changes compound to BREAKING.
        """
        if not self.impacts:
            self.compound_severity = Severity.NO_CHANGE
            if self.unresolved:
                self.summary = (
                    "No readable behavioral changes; couldn't read "
                    f"{len(self.unreadable_fields)} changed field(s): "
                    + ", ".join(self.unreadable_fields)
                )
            return

        max_severity = max(i.severity for i in self.impacts)
        significant_count = sum(1 for i in self.impacts if i.severity >= Severity.SIGNIFICANT)

        if max_severity == Severity.BREAKING:
            self.compound_severity = Severity.BREAKING
        elif significant_count >= 3:
            self.compound_severity = Severity.BREAKING
        elif significant_count >= 2:
            self.compound_severity = Severity.SIGNIFICANT
        else:
            self.compound_severity = Severity(max_severity)

        parts = []
        if self.breaking_changes:
            dims = ", ".join(i.dimension.display_name for i in self.breaking_changes)
            parts.append(f"BREAKING in {dims}")
        sig = [i for i in self.impacts if i.severity == Severity.SIGNIFICANT]
        if sig:
            dims = ", ".join(i.dimension.display_name for i in sig)
            parts.append(f"significant in {dims}")
        minor = [i for i in self.impacts if i.severity == Severity.MINOR]
        if minor:
            parts.append(f"{len(minor)} minor")
        cosmetic = [i for i in self.impacts if i.severity == Severity.COSMETIC]
        if cosmetic:
            parts.append(f"{len(cosmetic)} cosmetic")

        if parts:
            self.summary = "; ".join(parts)
        else:
            self.summary = "No behavioral changes"

        if self.unresolved:
            fields = ", ".join(self.unreadable_fields)
            note = f"couldn't read {len(self.unreadable_fields)} changed field(s): {fields}"
            if parts:
                self.summary = f"{self.summary}; {note}"
            else:
                self.summary = f"No readable behavioral changes; {note}"
