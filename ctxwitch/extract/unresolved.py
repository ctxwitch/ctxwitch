"""Find behavior-bearing changes the static extractor could not read.

Two sources:

1. **Dynamic values.** A field whose value is computed at runtime (a prompt
   from `load_prompt("v2")`, `model=settings.cheap_model`, a tool list from a
   factory, the runtime parts of an f-string) is recorded per snapshot with a
   fingerprint of the expression and of what it references in the file. If
   the fingerprint differs between the two versions — or the field switched
   between readable and unreadable — the value may have changed and we can't
   say how. An *untouched* dynamic value is not reported: being unreadable is
   not a change.

2. **Agent logic.** Functions registered with the agent — tools, graph
   routers and nodes, guardrails, callbacks — are fingerprinted with
   formatting, comments, docstrings, logging and local names normalized away.
   If a body changed, what the agent *does* may have changed; there is no
   deterministic way to score it, so it is reported as couldn't-read with the
   dimension that logic drives, never as a guessed severity.
"""

from __future__ import annotations

from typing import Dict, List, Optional

from ctxwitch.core.dimensions import Dimension, UnresolvedChange
from ctxwitch.extract.base import BehavioralSnapshot

D = Dimension

# Which dimensions an unreadable field can move. Empty = any prompt-driven one.
FIELD_DIMENSIONS: Dict[str, List[Dimension]] = {
    "system_prompt": [],
    "model": [D.TASK_SCOPE],
    "temperature": [D.INTERACTION_STYLE],
    "sampling": [D.INTERACTION_STYLE],
    "max_tokens": [D.OUTPUT_FORMAT],
    "tool_definitions": [D.TOOLS_CAPABILITY],
    "mcp_servers": [D.TOOLS_CAPABILITY],
    "handoffs": [D.AUTONOMY, D.TASK_SCOPE],
    "hitl": [D.AUTONOMY, D.SAFETY],
    "limits": [D.AUTONOMY],
    "tool_choice": [D.TOOLS_CAPABILITY],
    "output_schema": [D.OUTPUT_FORMAT],
    "reasoning": [D.TASK_SCOPE],
    "autonomy": [D.AUTONOMY],
    "guardrails": [D.SAFETY],
    "rag_config": [D.KNOWLEDGE_SCOPE],
    "memory": [D.MEMORY_POLICY],
    "kwargs": [],
}

ROLE_DIMENSIONS: Dict[str, List[Dimension]] = {
    "tool": [D.TOOLS_CAPABILITY],
    "router": [D.AUTONOMY, D.TASK_SCOPE],
    "node": [D.TASK_SCOPE],
    "guardrail": [D.SAFETY],
    "callback": [D.SAFETY, D.AUTONOMY],
}

_ROLE_WORDS = {
    "tool": "tool",
    "router": "graph router",
    "node": "graph node",
    "guardrail": "guardrail",
    "callback": "agent callback",
}

_FIELD_WORDS = {
    "system_prompt": "the system prompt",
    "model": "the model",
    "temperature": "the temperature",
    "sampling": "a sampling parameter",
    "max_tokens": "the output-token limit",
    "tool_definitions": "the tool list",
    "mcp_servers": "the MCP server list",
    "handoffs": "the handoff / sub-agent list",
    "hitl": "the human-approval settings",
    "limits": "a turn / iteration limit",
    "tool_choice": "tool_choice",
    "output_schema": "the output schema",
    "reasoning": "the reasoning settings",
    "autonomy": "an autonomy setting",
    "guardrails": "the guardrails",
    "kwargs": "settings passed via **kwargs",
}


def _has_static_value(snap: BehavioralSnapshot, field: str) -> bool:
    if field == "system_prompt":
        return bool(snap.system_prompt.strip())
    if field == "tool_definitions":
        return bool(snap.tools)
    val = getattr(snap, field, None)
    if field == "sampling":
        val = snap.sampling
    return val not in (None, "", [], {})


def find_unresolved(
    old: Optional[BehavioralSnapshot], new: Optional[BehavioralSnapshot]
) -> List[UnresolvedChange]:
    """Couldn't-read entries for one (old, new) snapshot pair."""
    if old is None or new is None:
        return []
    out: List[UnresolvedChange] = []

    fields = list(dict.fromkeys(list(old.dynamic_exprs) + list(new.dynamic_exprs)))
    for field in fields:
        o = old.dynamic_exprs.get(field)
        n = new.dynamic_exprs.get(field)
        what = _FIELD_WORDS.get(field, field)
        if o and n:
            if o.get("fp") == n.get("fp"):
                continue  # the same unreadable expression in both versions
            reason = (
                f"Couldn't read {what}: it is computed at runtime and the expression "
                f"changed (was `{o.get('expr') or '?'}`, now `{n.get('expr') or '?'}`)."
            )
            old_expr, new_expr = o.get("expr", ""), n.get("expr", "")
        elif n:
            if _has_static_value(old, field):
                reason = (f"Couldn't read {what}: it was a literal before and is now "
                          f"computed at runtime (`{n.get('expr') or '?'}`).")
            else:
                reason = (f"Couldn't read {what}: it is now set from a runtime value "
                          f"(`{n.get('expr') or '?'}`).")
            old_expr, new_expr = "", n.get("expr", "")
        else:  # only the old version was unreadable
            reason = (f"Couldn't read the previous value of {what} (`{o.get('expr') or '?'}`, "
                      "computed at runtime), so the new value can't be compared with it.")
            old_expr, new_expr = o.get("expr", ""), ""
        out.append(UnresolvedChange(
            field=field,
            reason=reason,
            dimensions=list(FIELD_DIMENSIONS.get(field, [])),
            kind="dynamic_value",
            old_expr=old_expr,
            new_expr=new_expr,
        ))

    for key in sorted(set(old.code_fingerprints) & set(new.code_fingerprints)):
        o, n = old.code_fingerprints[key], new.code_fingerprints[key]
        if o.get("fp") == n.get("fp"):
            continue
        role = n.get("role", "tool")
        label = key.split(":", 1)[1] if ":" in key else key
        fn = n.get("function", label)
        via = f" (function `{fn}`)" if fn != label else ""
        out.append(UnresolvedChange(
            field=key,
            reason=(
                f"Couldn't read a code change: the body of {_ROLE_WORDS.get(role, role)} "
                f"'{label}'{via} or a helper it calls changed. Static analysis can't tell "
                "what the new code does — review it or run this logic's tests/evals."
            ),
            dimensions=list(ROLE_DIMENSIONS.get(role, [])),
            kind="code_change",
            old_expr=f"{fn}@L{o.get('line', '?')}",
            new_expr=f"{fn}@L{n.get('line', '?')}",
        ))
    return out
