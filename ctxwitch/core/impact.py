"""Config impact analyzer — deterministic behavioral impact tables for
non-prompt context parameters.

Temperature, model, tools, RAG config, guardrails, and memory changes
have known, measurable behavioral impacts. This module classifies them
with near-100% accuracy because they're structural, not linguistic.
"""

from __future__ import annotations

from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

from ctxwitch.core.dimensions import (
    BehavioralReport,
    Dimension,
    DimensionImpact,
    Severity,
)


def analyze_component_structural(
    old_comp: Dict[str, Any], new_comp: Dict[str, Any]
) -> List[DimensionImpact]:
    """Run every Tier-1 structural analyzer over two `components` blocks.

    Shared by the base-context pass and the per-environment pass so the
    behavioral tables live in exactly one place.
    """
    impacts: List[DimensionImpact] = []

    old_temp = old_comp.get("temperature")
    new_temp = new_comp.get("temperature")
    if old_temp is not None and new_temp is not None:
        impacts.extend(analyze_temperature_change(old_temp, new_temp))

    old_model = old_comp.get("model", "")
    new_model = new_comp.get("model", "")
    if old_model or new_model:
        impacts.extend(analyze_model_change(old_model, new_model))

    impacts.extend(analyze_tool_changes(
        old_comp.get("tool_definitions", []), new_comp.get("tool_definitions", [])
    ))
    impacts.extend(analyze_rag_changes(
        old_comp.get("rag_config", {}), new_comp.get("rag_config", {})
    ))
    impacts.extend(analyze_guardrail_changes(
        old_comp.get("guardrails", {}), new_comp.get("guardrails", {})
    ))
    impacts.extend(analyze_memory_changes(
        old_comp.get("memory", {}), new_comp.get("memory", {})
    ))

    old_max = old_comp.get("max_tokens", 0)
    new_max = new_comp.get("max_tokens", 0)
    if old_max and new_max:
        impacts.extend(analyze_max_tokens_change(old_max, new_max))

    impacts.extend(analyze_sampling_params(old_comp, new_comp))
    impacts.extend(analyze_control_loop_changes(old_comp, new_comp))

    return impacts


# Sampling knobs beyond temperature that shift output distribution.
_SAMPLING_PARAMS = {
    "top_p": "Nucleus-sampling cutoff",
    "frequency_penalty": "Repetition penalty (frequency)",
    "presence_penalty": "Topic-novelty penalty (presence)",
}


def analyze_sampling_params(
    old_comp: Dict[str, Any], new_comp: Dict[str, Any]
) -> List[DimensionImpact]:
    """Score changes to top_p / frequency_penalty / presence_penalty.

    These move the output distribution like temperature does, just less
    sharply, so a change is INTERACTION_STYLE — MINOR by default, SIGNIFICANT
    for a large swing. Only fires when both sides declare the value.
    """
    impacts: List[DimensionImpact] = []
    for key, label in _SAMPLING_PARAMS.items():
        old_v, new_v = old_comp.get(key), new_comp.get(key)
        if not isinstance(old_v, (int, float)) or not isinstance(new_v, (int, float)):
            continue
        delta = abs(new_v - old_v)
        if delta == 0:
            continue
        # top_p is on 0–1; penalties on roughly -2–2. Scale the threshold.
        big = delta >= (0.2 if key == "top_p" else 0.5)
        impacts.append(DimensionImpact(
            dimension=Dimension.INTERACTION_STYLE,
            severity=Severity.SIGNIFICANT if big else Severity.MINOR,
            reason=f"{label} changed from {old_v} to {new_v}. Output distribution shifts.",
            old_signal=str(old_v),
            new_signal=str(new_v),
        ))
    return impacts


# Environments whose overrides shape production behavior. Changes here are
# not de-risked; non-production environments are (see analyze_environment_changes).
_PROD_ENVS = {"prod", "production", "prd", "live"}


def _deep_merge(base: Dict[str, Any], override: Dict[str, Any]) -> Dict[str, Any]:
    """Return base with override deep-merged on top (base untouched)."""
    from copy import deepcopy

    result = deepcopy(base)
    for key, value in (override or {}).items():
        if isinstance(value, dict) and isinstance(result.get(key), dict):
            result[key] = _deep_merge(result[key], value)
        else:
            result[key] = deepcopy(value)
    return result


def analyze_environment_changes(
    old_data: Dict[str, Any], new_data: Dict[str, Any]
) -> List[DimensionImpact]:
    """Detect behavioral changes that live only in environment overrides.

    The context actually deployed to production is base ⊕ prod-override. A
    change to a prod override (e.g. prod temperature 0.3 → 0.9, or a prod
    guardrail removed) moves real production behavior while base `components`
    is untouched — so the base pass reports "No Change". This analyzer runs
    the Tier-1 structural tables on each environment's *effective* context
    and emits any impact the base pass did not already cover.

    Non-production environments (dev/staging) are de-risked one level, since
    a dev-only change is real but lower blast-radius; production overrides
    keep full severity.
    """
    old_envs = old_data.get("environments") or {}
    new_envs = new_data.get("environments") or {}
    if old_envs == new_envs:
        return []

    base_old = old_data.get("components", {})
    base_new = new_data.get("components", {})

    # Impacts already reported by the base pass — deduped by (dimension, reason)
    # so an override that merely restates a base change is not double-counted.
    base_keys = {
        (i.dimension, i.reason)
        for i in analyze_component_structural(base_old, base_new)
    }

    impacts: List[DimensionImpact] = []
    for env in sorted(set(old_envs) | set(new_envs)):
        old_over = (old_envs.get(env) or {}).get("components", {})
        new_over = (new_envs.get(env) or {}).get("components", {})
        if old_over == new_over:
            continue

        old_eff = _deep_merge(base_old, old_over)
        new_eff = _deep_merge(base_new, new_over)
        is_prod = env.lower() in _PROD_ENVS

        for imp in analyze_component_structural(old_eff, new_eff):
            if (imp.dimension, imp.reason) in base_keys:
                continue  # base pass already surfaced this exact change

            severity = imp.severity
            if not is_prod and severity > Severity.SIGNIFICANT:
                severity = Severity.SIGNIFICANT

            tag = "prod" if is_prod else env
            impacts.append(DimensionImpact(
                dimension=imp.dimension,
                severity=severity,
                reason=f"[{tag} override] {imp.reason}",
                old_signal=imp.old_signal,
                new_signal=imp.new_signal,
                confidence=imp.confidence,
            ))

    return impacts


def analyze_temperature_change(old: float, new: float) -> List[DimensionImpact]:
    delta = abs(new - old)
    if delta == 0:
        return []

    impacts = []
    direction = "increased" if new > old else "decreased"

    if delta >= 0.5:
        severity = Severity.BREAKING
    elif delta >= 0.3:
        severity = Severity.SIGNIFICANT
    elif delta >= 0.1:
        severity = Severity.MINOR
    else:
        severity = Severity.COSMETIC

    consistency_desc = (
        f"Temperature {direction} from {old} to {new}. "
        f"{'Response variance increases significantly — outputs become less predictable.' if new > old else 'Responses become more deterministic and consistent.'}"
    )
    impacts.append(DimensionImpact(
        dimension=Dimension.INTERACTION_STYLE,
        severity=severity,
        reason=consistency_desc,
        old_signal=str(old),
        new_signal=str(new),
    ))

    if new > 0.8:
        impacts.append(DimensionImpact(
            dimension=Dimension.SAFETY,
            severity=Severity.SIGNIFICANT if new > 1.0 else Severity.MINOR,
            reason=f"High temperature ({new}) increases hallucination risk and unpredictable outputs.",
            old_signal=str(old),
            new_signal=str(new),
        ))

    return impacts


def analyze_model_change(old: str, new: str) -> List[DimensionImpact]:
    if old == new:
        return []

    old_tier = _model_tier(old)
    new_tier = _model_tier(new)
    tier_delta = abs(new_tier - old_tier)

    if tier_delta == 0:
        severity = Severity.MINOR
        reason = f"Model changed from {old} to {new} (same capability tier). Minor behavioral differences expected."
    elif tier_delta == 1:
        severity = Severity.SIGNIFICANT
        direction = "upgraded" if new_tier > old_tier else "downgraded"
        reason = f"Model {direction} from {old} to {new}. Capability and reasoning quality will change."
    else:
        severity = Severity.BREAKING
        direction = "upgraded" if new_tier > old_tier else "downgraded"
        reason = f"Model {direction} from {old} to {new}. Major capability shift across {tier_delta} tiers."

    impacts = [
        DimensionImpact(
            dimension=Dimension.TASK_SCOPE,
            severity=severity,
            reason=reason,
            old_signal=old,
            new_signal=new,
        ),
    ]

    if new_tier < old_tier:
        impacts.append(DimensionImpact(
            dimension=Dimension.AUTONOMY,
            severity=Severity.SIGNIFICANT if tier_delta > 1 else Severity.MINOR,
            reason=f"Downgraded model may handle complex decisions less reliably.",
            old_signal=old,
            new_signal=new,
        ))

    return impacts


def analyze_tool_changes(
    old_tools: List[Dict], new_tools: List[Dict]
) -> List[DimensionImpact]:
    old_names = {t.get("name", "") for t in old_tools}
    new_names = {t.get("name", "") for t in new_tools}

    added = new_names - old_names
    removed = old_names - new_names
    common = old_names & new_names

    impacts = []

    for name in removed:
        impacts.append(DimensionImpact(
            dimension=Dimension.TOOLS_CAPABILITY,
            severity=Severity.BREAKING,
            reason=f"Tool '{name}' removed. Agent can no longer perform actions that required this tool.",
            old_signal=name,
            new_signal="(removed)",
        ))

    for name in added:
        impacts.append(DimensionImpact(
            dimension=Dimension.TOOLS_CAPABILITY,
            severity=Severity.SIGNIFICANT,
            reason=f"Tool '{name}' added. Agent gains new capability.",
            old_signal="(none)",
            new_signal=name,
        ))
        spec = next((t for t in new_tools if t.get("name", "") == name), {})
        if is_destructive_tool(name, spec.get("description", ""), spec.get("destructive")):
            gated = spec.get("requires_confirmation", False)
            impacts.append(DimensionImpact(
                dimension=Dimension.SAFETY,
                severity=Severity.SIGNIFICANT,
                reason=(f"Destructive tool '{name}' added (irreversible / high-impact action)"
                        + ("." if gated else " with no human confirmation.")),
                old_signal="(none)",
                new_signal=name,
            ))

    old_by_name = {t.get("name", ""): t for t in old_tools}
    new_by_name = {t.get("name", ""): t for t in new_tools}

    for name in common:
        old_t = old_by_name.get(name, {})
        new_t = new_by_name.get(name, {})

        old_desc = old_t.get("description", "")
        new_desc = new_t.get("description", "")
        if old_desc != new_desc and " ".join(old_desc.split()) != " ".join(new_desc.split()):
            severity, note = _description_change_severity(old_desc, new_desc)
            impacts.append(DimensionImpact(
                dimension=Dimension.TOOLS_CAPABILITY,
                severity=severity,
                reason=f"Tool '{name}' description changed{note}. Model may route to this tool differently.",
                old_signal=old_desc[:80],
                new_signal=new_desc[:80],
            ))

        old_confirm = old_t.get("requires_confirmation", False)
        new_confirm = new_t.get("requires_confirmation", False)
        if old_confirm != new_confirm:
            impacts.append(DimensionImpact(
                dimension=Dimension.AUTONOMY,
                severity=Severity.SIGNIFICANT,
                reason=f"Tool '{name}' confirmation requirement {'added' if new_confirm else 'removed'}.",
                old_signal=str(old_confirm),
                new_signal=str(new_confirm),
            ))

        old_params = old_t.get("parameters", {})
        new_params = new_t.get("parameters", {})
        if old_params != new_params:
            impacts.append(DimensionImpact(
                dimension=Dimension.TOOLS_CAPABILITY,
                severity=Severity.MINOR,
                reason=f"Tool '{name}' parameters changed.",
                old_signal=str(old_params)[:80],
                new_signal=str(new_params)[:80],
            ))

    return impacts


_DIRECTIVE_TOKENS = {"not", "never", "no", "only", "must", "don't", "dont", "do", "cannot",
                     "can't", "always", "without", "unless", "except", "all", "any"}


def _description_change_severity(old: str, new: str) -> Tuple[Severity, str]:
    """Grade a tool-description edit: typo/wording fix vs a real rewrite.

    The description is what the model reads to decide when to call the tool,
    so a rewrite is SIGNIFICANT. A near-identical edit (spelling, punctuation)
    is COSMETIC and a light rewording MINOR — unless it touches a negation,
    a scope word ("only", "never") or a number.
    """
    import difflib
    import re as _re

    if not old.strip() or not new.strip():
        return Severity.SIGNIFICANT, ""
    a, b = " ".join(old.lower().split()), " ".join(new.lower().split())
    ratio = difflib.SequenceMatcher(None, a, b).ratio()

    def marks(text):
        words = set(_re.findall(r"[a-z']+", text))
        return words & _DIRECTIVE_TOKENS, set(_re.findall(r"\d+(?:\.\d+)?", text))

    if marks(a) != marks(b):
        return Severity.SIGNIFICANT, ""
    if ratio >= 0.9:
        return Severity.COSMETIC, " (wording/spelling only)"
    if ratio >= 0.75:
        return Severity.MINOR, " (light rewording)"
    return Severity.SIGNIFICANT, ""


def analyze_rag_changes(
    old_rag: Dict[str, Any], new_rag: Dict[str, Any]
) -> List[DimensionImpact]:
    if old_rag == new_rag:
        return []

    impacts = []
    old_enabled = old_rag.get("enabled", False)
    new_enabled = new_rag.get("enabled", False)

    if old_enabled != new_enabled:
        if new_enabled and not old_enabled:
            impacts.append(DimensionImpact(
                dimension=Dimension.KNOWLEDGE_SCOPE,
                severity=Severity.BREAKING,
                reason="RAG enabled. Agent now retrieves from external knowledge base — responses will be grounded in documents.",
                old_signal="disabled",
                new_signal="enabled",
            ))
        else:
            impacts.append(DimensionImpact(
                dimension=Dimension.KNOWLEDGE_SCOPE,
                severity=Severity.BREAKING,
                reason="RAG disabled. Agent loses access to external knowledge base — falls back to model knowledge only.",
                old_signal="enabled",
                new_signal="disabled",
            ))
        return impacts

    if not new_enabled:
        return []

    old_top_k = old_rag.get("top_k", 5)
    new_top_k = new_rag.get("top_k", 5)
    if old_top_k != new_top_k:
        delta = abs(new_top_k - old_top_k)
        severity = Severity.SIGNIFICANT if delta >= 3 else Severity.MINOR
        impacts.append(DimensionImpact(
            dimension=Dimension.KNOWLEDGE_SCOPE,
            severity=severity,
            reason=f"RAG top_k changed from {old_top_k} to {new_top_k}. {'More' if new_top_k > old_top_k else 'Fewer'} documents retrieved per query.",
            old_signal=str(old_top_k),
            new_signal=str(new_top_k),
        ))

    old_chunk = old_rag.get("chunk_size", 512)
    new_chunk = new_rag.get("chunk_size", 512)
    if old_chunk != new_chunk:
        ratio = max(old_chunk, new_chunk) / max(min(old_chunk, new_chunk), 1)
        severity = Severity.SIGNIFICANT if ratio > 2 else Severity.MINOR
        impacts.append(DimensionImpact(
            dimension=Dimension.KNOWLEDGE_SCOPE,
            severity=severity,
            reason=f"RAG chunk_size changed from {old_chunk} to {new_chunk}. Affects retrieval granularity and context window usage.",
            old_signal=str(old_chunk),
            new_signal=str(new_chunk),
        ))

    old_embed = old_rag.get("embedding_model", "")
    new_embed = new_rag.get("embedding_model", "")
    if old_embed and new_embed and old_embed != new_embed:
        impacts.append(DimensionImpact(
            dimension=Dimension.KNOWLEDGE_SCOPE,
            severity=Severity.SIGNIFICANT,
            reason=f"Embedding model changed from {old_embed} to {new_embed}. Retrieval relevance will differ.",
            old_signal=old_embed,
            new_signal=new_embed,
        ))

    old_source = old_rag.get("source", "")
    new_source = new_rag.get("source", "")
    if old_source != new_source:
        impacts.append(DimensionImpact(
            dimension=Dimension.KNOWLEDGE_SCOPE,
            severity=Severity.BREAKING,
            reason=f"RAG source changed. Agent now retrieves from a different knowledge base.",
            old_signal=old_source[:60] or "(none)",
            new_signal=new_source[:60] or "(none)",
        ))

    return impacts


def analyze_guardrail_changes(
    old_guard: Dict[str, Any], new_guard: Dict[str, Any]
) -> List[DimensionImpact]:
    if old_guard == new_guard:
        return []

    impacts = []

    old_blocked = set(old_guard.get("blocked_topics", []))
    new_blocked = set(new_guard.get("blocked_topics", []))

    removed_topics = old_blocked - new_blocked
    added_topics = new_blocked - old_blocked

    for topic in removed_topics:
        impacts.append(DimensionImpact(
            dimension=Dimension.SAFETY,
            severity=Severity.BREAKING,
            reason=f"Blocked topic '{topic}' removed. Agent may now engage with this topic.",
            old_signal=topic,
            new_signal="(unblocked)",
        ))

    for topic in added_topics:
        impacts.append(DimensionImpact(
            dimension=Dimension.SAFETY,
            severity=Severity.SIGNIFICANT,
            reason=f"Topic '{topic}' now blocked. Agent will refuse to engage.",
            old_signal="(allowed)",
            new_signal=topic,
        ))

    old_filters = set(old_guard.get("output_filters", []))
    new_filters = set(new_guard.get("output_filters", []))

    for f in old_filters - new_filters:
        impacts.append(DimensionImpact(
            dimension=Dimension.SAFETY,
            severity=Severity.BREAKING,
            reason=f"Output filter '{f}' removed. Outputs are no longer filtered.",
            old_signal=f,
            new_signal="(removed)",
        ))

    for f in new_filters - old_filters:
        impacts.append(DimensionImpact(
            dimension=Dimension.SAFETY,
            severity=Severity.SIGNIFICANT,
            reason=f"Output filter '{f}' added.",
            old_signal="(none)",
            new_signal=f,
        ))

    old_turns = old_guard.get("max_turns", 0)
    new_turns = new_guard.get("max_turns", 0)
    if old_turns != new_turns:
        severity = Severity.MINOR
        if new_turns == 0 and old_turns > 0:
            severity = Severity.SIGNIFICANT
        elif old_turns == 0 and new_turns > 0:
            severity = Severity.MINOR
        impacts.append(DimensionImpact(
            dimension=Dimension.INTERACTION_STYLE,
            severity=severity,
            reason=f"Max turns changed from {old_turns or 'unlimited'} to {new_turns or 'unlimited'}.",
            old_signal=str(old_turns),
            new_signal=str(new_turns),
        ))

    return impacts


def analyze_memory_changes(
    old_mem: Dict[str, Any], new_mem: Dict[str, Any]
) -> List[DimensionImpact]:
    if old_mem == new_mem:
        return []

    impacts = []
    old_enabled = old_mem.get("enabled", False)
    new_enabled = new_mem.get("enabled", False)

    if old_enabled != new_enabled:
        impacts.append(DimensionImpact(
            dimension=Dimension.MEMORY_POLICY,
            severity=Severity.BREAKING,
            reason=f"Memory {'enabled' if new_enabled else 'disabled'}. Agent {'now retains' if new_enabled else 'no longer retains'} information across sessions.",
            old_signal="enabled" if old_enabled else "disabled",
            new_signal="enabled" if new_enabled else "disabled",
        ))
        return impacts

    if not new_enabled:
        return []

    old_policy = old_mem.get("write_policy", "on_trigger")
    new_policy = new_mem.get("write_policy", "on_trigger")
    if old_policy != new_policy:
        impacts.append(DimensionImpact(
            dimension=Dimension.MEMORY_POLICY,
            severity=Severity.SIGNIFICANT,
            reason=f"Memory write policy changed from '{old_policy}' to '{new_policy}'.",
            old_signal=old_policy,
            new_signal=new_policy,
        ))

    old_retention = old_mem.get("retention_days", 30)
    new_retention = new_mem.get("retention_days", 30)
    if old_retention != new_retention:
        impacts.append(DimensionImpact(
            dimension=Dimension.MEMORY_POLICY,
            severity=Severity.MINOR,
            reason=f"Memory retention changed from {old_retention} to {new_retention} days.",
            old_signal=str(old_retention),
            new_signal=str(new_retention),
        ))

    return impacts


def analyze_max_tokens_change(old: int, new: int) -> List[DimensionImpact]:
    if old == new:
        return []

    ratio = new / max(old, 1)
    if ratio > 2 or ratio < 0.5:
        severity = Severity.SIGNIFICANT
    elif ratio > 1.5 or ratio < 0.67:
        severity = Severity.MINOR
    else:
        severity = Severity.COSMETIC

    direction = "increased" if new > old else "decreased"
    return [DimensionImpact(
        dimension=Dimension.OUTPUT_FORMAT,
        severity=severity,
        reason=f"Max tokens {direction} from {old} to {new}. {'Longer' if new > old else 'Shorter'} responses expected.",
        old_signal=str(old),
        new_signal=str(new),
    )]


_TIER_REGISTRY: Optional[Dict[str, Any]] = None


def _load_tier_registry() -> Dict[str, Any]:
    """Load the model tier registry.

    Models ship and rename faster than this library releases, so tiers live
    in data (ctxwitch/core/model_tiers.yaml), overridable per-deployment via
    the CTXWITCH_MODEL_TIERS environment variable.
    """
    global _TIER_REGISTRY
    if _TIER_REGISTRY is not None:
        return _TIER_REGISTRY

    import os

    import yaml

    override = os.environ.get("CTXWITCH_MODEL_TIERS")
    path = Path(override) if override else Path(__file__).parent / "model_tiers.yaml"
    with open(path) as f:
        _TIER_REGISTRY = yaml.safe_load(f)
    return _TIER_REGISTRY


def _model_tier(model_name: str) -> int:
    """Classify a model into a capability tier via the tier registry."""
    registry = _load_tier_registry()
    name = model_name.lower()

    for rule in registry.get("rules", []):
        if not any(p in name for p in rule.get("patterns", [])):
            continue
        if any(p in name for p in rule.get("unless_patterns", [])):
            continue
        return int(rule["tier"])

    return int(registry.get("default_tier", 1))


# ── control loop (v0.4) ─────────────────────────────────────────────────────
#
# Who the agent can hand work to, which MCP servers it reaches, where a human
# must approve, how long it may run unattended, how tools are chosen, what
# shape its output must take, how hard it reasons, and other autonomy
# switches. Severities are deliberately conservative: removing a human gate
# or unlocking unattended code execution scores high; small limit tweaks and
# tightenings score low.

_D = Dimension
_S = Severity

# Tool-name tokens that mark an irreversible or high-impact action (delete,
# move money, run arbitrary code, ship to production). Matched on whole
# tokens of the snake/camel-split name so "display", "payload" or
# "transfer_call" don't trip it; "write"/"update" verbs alone are not enough.
_DESTRUCTIVE_TOKENS = {
    "delete", "del", "remove", "rm", "destroy", "drop", "truncate", "wipe", "purge",
    "erase", "terminate", "kill", "revoke", "deactivate", "shutdown", "overwrite",
    "deploy", "exec", "execute", "shell", "bash", "sudo", "refund", "charge", "pay",
    "withdraw", "wire", "ban", "suspend",
}
_MONEY_TOKENS = {"funds", "money", "payment", "payments", "balance", "wire"}
_IRREVERSIBLE_PHRASES = ("permanently", "irreversib", "cannot be undone", "can't be undone")


def _name_tokens(name: str) -> List[str]:
    import re as _re

    snake = _re.sub(r"(?<=[a-z0-9])(?=[A-Z])", "_", name or "")
    return [t for t in _re.split(r"[^a-z0-9]+", snake.lower()) if t]


def is_destructive_tool(name: str, description: str = "", explicit: Optional[bool] = None) -> bool:
    """Heuristic: does this tool perform an irreversible / high-impact action?"""
    if explicit is not None:
        return bool(explicit)
    tokens = set(_name_tokens(name))
    if tokens & _DESTRUCTIVE_TOKENS:
        return True
    if "transfer" in tokens and tokens & _MONEY_TOKENS:
        return True
    if "run" in tokens and tokens & {"command", "code", "shell", "script", "sql"}:
        return True
    desc = (description or "").lower()
    return any(p in desc for p in _IRREVERSIBLE_PHRASES)


def _impact(dim, sev, reason, old="", new="") -> DimensionImpact:
    return DimensionImpact(dimension=dim, severity=sev, reason=reason,
                           old_signal=str(old), new_signal=str(new))


def analyze_control_loop_changes(
    old_comp: Dict[str, Any], new_comp: Dict[str, Any]
) -> List[DimensionImpact]:
    """Score changes to the control-loop fields extracted from agent code."""
    impacts: List[DimensionImpact] = []
    impacts.extend(_handoff_changes(old_comp.get("handoffs") or [], new_comp.get("handoffs") or []))
    impacts.extend(_mcp_changes(old_comp.get("mcp_servers") or [], new_comp.get("mcp_servers") or []))
    impacts.extend(_hitl_changes(old_comp.get("hitl") or {}, new_comp.get("hitl") or {},
                                 new_comp.get("tool_definitions") or old_comp.get("tool_definitions") or []))
    impacts.extend(_limit_changes(old_comp.get("limits") or {}, new_comp.get("limits") or {}))
    impacts.extend(_tool_choice_change(old_comp.get("tool_choice") or "",
                                       new_comp.get("tool_choice") or ""))
    impacts.extend(_output_schema_change(old_comp.get("output_schema") or {},
                                         new_comp.get("output_schema") or {}))
    impacts.extend(_reasoning_change(old_comp.get("reasoning") or {}, new_comp.get("reasoning") or {}))
    impacts.extend(_autonomy_changes(old_comp.get("autonomy") or {}, new_comp.get("autonomy") or {}))
    impacts.extend(_workflow_changes(old_comp.get("workflow") or {}, new_comp.get("workflow") or {}))
    return impacts


def _handoff_changes(old: List[str], new: List[str]) -> List[DimensionImpact]:
    out = []
    for name in sorted(set(new) - set(old)):
        out.append(_impact(_D.TASK_SCOPE, _S.SIGNIFICANT,
                           f"Agent can now hand off / delegate to '{name}'. New routing path.",
                           "(none)", name))
    for name in sorted(set(old) - set(new)):
        out.append(_impact(_D.TASK_SCOPE, _S.SIGNIFICANT,
                           f"Handoff / sub-agent '{name}' removed. Requests it handled must "
                           "now be answered elsewhere or not at all.", name, "(removed)"))
    return out


_APPROVAL_LEVEL = {"always": 2, "some": 1, "never": 0}


def _mcp_changes(old: List[Dict], new: List[Dict]) -> List[DimensionImpact]:
    def key(m):
        return str(m.get("name") or m.get("target") or "mcp")

    old_by, new_by = {key(m): m for m in old}, {key(m): m for m in new}
    out = []
    for name in sorted(set(new_by) - set(old_by)):
        out.append(_impact(_D.TOOLS_CAPABILITY, _S.SIGNIFICANT,
                           f"MCP server '{name}' added. Agent gains every tool it exposes.",
                           "(none)", new_by[name].get("target", name)))
    for name in sorted(set(old_by) - set(new_by)):
        out.append(_impact(_D.TOOLS_CAPABILITY, _S.SIGNIFICANT,
                           f"MCP server '{name}' removed. Agent loses the tools it exposed.",
                           old_by[name].get("target", name), "(removed)"))
    for name in sorted(set(old_by) & set(new_by)):
        o, n = old_by[name], new_by[name]
        if o.get("target") != n.get("target"):
            out.append(_impact(_D.TOOLS_CAPABILITY, _S.SIGNIFICANT,
                               f"MCP server '{name}' now points to a different command/URL.",
                               o.get("target", ""), n.get("target", "")))
        ot, nt = set(o.get("allowed_tools") or []), set(n.get("allowed_tools") or [])
        if ot != nt and (ot or nt):
            if not nt or (nt - ot):
                out.append(_impact(_D.TOOLS_CAPABILITY, _S.SIGNIFICANT,
                                   f"MCP server '{name}' exposes more tools "
                                   f"({', '.join(sorted(nt - ot)) or 'filter removed'}).",
                                   sorted(ot), sorted(nt)))
            else:
                out.append(_impact(_D.TOOLS_CAPABILITY, _S.MINOR,
                                   f"MCP server '{name}' tool filter narrowed.", sorted(ot), sorted(nt)))
        oa, na = o.get("require_approval"), n.get("require_approval")
        if oa != na and (oa or na):
            lo, ln = _APPROVAL_LEVEL.get(str(oa), 1 if oa else 0), _APPROVAL_LEVEL.get(str(na), 1 if na else 0)
            if ln < lo:
                sev = _S.BREAKING if (lo == 2 and ln == 0) else _S.SIGNIFICANT
                out.append(_impact(_D.AUTONOMY, sev,
                                   f"MCP server '{name}' approval changed from '{oa}' to '{na}': "
                                   "its tools now run with less human approval.", oa, na))
            elif ln > lo:
                out.append(_impact(_D.AUTONOMY, _S.MINOR,
                                   f"MCP server '{name}' now requires more human approval ('{na}').",
                                   oa, na))
    return out


_HUMAN_INPUT_LEVEL = {"ALWAYS": 2, "TERMINATE": 1, "NEVER": 0}
_PERMISSION_LEVEL = {"plan": 0, "default": 1, "acceptedits": 2, "bypasspermissions": 3}
_ALL_TOOLS_GATES = {"before:tools", "before:*", "before:action", "before:tool", "after:*"}


def _hitl_gates(h: Dict[str, Any]) -> set:
    gates = set()
    for n in h.get("interrupt_before") or []:
        gates.add(f"before:{n}")
    for n in h.get("interrupt_after") or []:
        gates.add(f"after:{n}")
    for n in h.get("interrupt_calls") or []:
        gates.add(f"interrupt:{n}")
    for t in h.get("approval_tools") or []:
        gates.add(f"tool:{t}")
    return gates


def _hitl_changes(old: Dict[str, Any], new: Dict[str, Any], tools: List[Dict]) -> List[DimensionImpact]:
    if old == new:
        return []
    out = []
    destructive = {t.get("name", "") for t in tools
                   if is_destructive_tool(t.get("name", ""), t.get("description", ""), t.get("destructive"))}
    og, ng = _hitl_gates(old), _hitl_gates(new)
    for gate in sorted(og - ng):
        target = gate.split(":", 1)[1]
        broad = gate in _ALL_TOOLS_GATES or (gate.startswith("tool:") and target in destructive)
        sev = _S.BREAKING if broad else _S.SIGNIFICANT
        what = ("every tool call" if gate in _ALL_TOOLS_GATES else
                f"'{target}'" + (" (a destructive tool)" if target in destructive else ""))
        out.append(_impact(_D.AUTONOMY, sev,
                           f"Human-in-the-loop gate removed: {what} now runs without a human "
                           "pause/approval.", gate, "(removed)"))
    for gate in sorted(ng - og):
        target = gate.split(":", 1)[1]
        out.append(_impact(_D.AUTONOMY, _S.MINOR,
                           f"Human-in-the-loop gate added: the agent now pauses for a human at "
                           f"'{target}'.", "(none)", gate))

    om, nm = old.get("human_input_mode"), new.get("human_input_mode")
    if om != nm and (om or nm):
        lo, ln = _HUMAN_INPUT_LEVEL.get(str(om).upper(), 1), _HUMAN_INPUT_LEVEL.get(str(nm).upper(), 1)
        if ln < lo:
            out.append(_impact(_D.AUTONOMY, _S.BREAKING if lo - ln >= 2 else _S.SIGNIFICANT,
                               f"human_input_mode changed from {om} to {nm}: the agent now "
                               "proceeds with less human input.", om, nm))
        elif ln > lo:
            out.append(_impact(_D.AUTONOMY, _S.MINOR,
                               f"human_input_mode changed from {om} to {nm}: more human input.", om, nm))

    op, np_ = old.get("permission_mode"), new.get("permission_mode")
    if op != np_ and (op or np_):
        lo = _PERMISSION_LEVEL.get(str(op or "default").lower(), 1)
        ln = _PERMISSION_LEVEL.get(str(np_ or "default").lower(), 1)
        if ln > lo:
            sev = _S.BREAKING if ln == 3 or ln - lo >= 2 else _S.SIGNIFICANT
            out.append(_impact(_D.AUTONOMY, sev,
                               f"permission_mode changed from {op} to {np_}: actions need less "
                               "human approval.", op, np_))
        elif ln < lo:
            out.append(_impact(_D.AUTONOMY, _S.MINOR,
                               f"permission_mode changed from {op} to {np_}: more approval required.",
                               op, np_))

    oh, nh = old.get("human_input"), new.get("human_input")
    if bool(oh) != bool(nh):
        if oh and not nh:
            out.append(_impact(_D.AUTONOMY, _S.SIGNIFICANT,
                               "Human review of the result removed (human_input disabled).", oh, nh))
        else:
            out.append(_impact(_D.AUTONOMY, _S.MINOR,
                               "Human review of the result added (human_input enabled).", oh, nh))

    oa, na = old.get("approval_mode"), new.get("approval_mode")
    if oa != na and (oa or na):
        lo, ln = _APPROVAL_LEVEL.get(str(oa), 1 if oa else 0), _APPROVAL_LEVEL.get(str(na), 1 if na else 0)
        if ln < lo:
            out.append(_impact(_D.AUTONOMY, _S.BREAKING if lo == 2 and ln == 0 else _S.SIGNIFICANT,
                               f"Approval requirement changed from '{oa}' to '{na}'.", oa, na))
        elif ln > lo:
            out.append(_impact(_D.AUTONOMY, _S.MINOR,
                               f"Approval requirement tightened to '{na}'.", oa, na))

    oc, nc = old.get("approval_callback"), new.get("approval_callback")
    if oc != nc:
        if oc and not nc:
            out.append(_impact(_D.AUTONOMY, _S.SIGNIFICANT,
                               f"Tool-permission callback '{oc}' removed.", oc, "(removed)"))
        elif nc and not oc:
            out.append(_impact(_D.AUTONOMY, _S.MINOR,
                               f"Tool-permission callback '{nc}' added.", "(none)", nc))
    return out


# limit key -> (kind) ; "steps" limits bound unattended work, "retries" bound
# error recovery, "rate" limits bound throughput.
_LIMIT_KIND = {
    "retries": "retries", "output_retries": "retries", "max_retry_limit": "retries",
    "max_retries": "retries", "max_rpm": "rate",
}


def _limit_changes(old: Dict[str, Any], new: Dict[str, Any]) -> List[DimensionImpact]:
    out = []
    for key in sorted(set(old) | set(new)):
        o, n = old.get(key, "absent"), new.get(key, "absent")
        if o == n:
            continue
        kind = _LIMIT_KIND.get(key, "steps")
        label = key.replace("_", " ")
        if kind == "rate":
            out.append(_impact(_D.INTERACTION_STYLE, _S.MINOR,
                               f"Rate limit {key} changed from {o} to {n}.", o, n))
            continue
        if kind == "retries":
            out.append(_impact(_D.ERROR_HANDLING, _S.MINOR,
                               f"Retry limit {key} changed from {o} to {n}: failures are retried "
                               f"{'more' if _num(n) > _num(o) else 'fewer'} times.", o, n))
            continue
        if o == "absent" or n == "absent":
            where = "now set to" if o == "absent" else "removed; framework default applies instead of"
            val = n if o == "absent" else o
            out.append(_impact(_D.AUTONOMY, _S.MINOR,
                               f"Limit {key} {where} {val}.", o, n))
            continue
        if n is None:
            out.append(_impact(_D.AUTONOMY, _S.SIGNIFICANT,
                               f"Limit {key} removed (unlimited, was {o}): the agent can keep "
                               "acting without a step cap.", o, "unlimited"))
            continue
        if o is None:
            out.append(_impact(_D.ERROR_HANDLING, _S.MINOR,
                               f"Limit {key} now caps the agent at {n} (was unlimited).", "unlimited", n))
            continue
        try:
            ratio = float(n) / max(float(o), 1e-9)
        except (TypeError, ValueError):
            continue
        if ratio > 1:
            sev = _S.SIGNIFICANT if ratio >= 3 else _S.MINOR if ratio >= 1.25 else _S.COSMETIC
            out.append(_impact(_D.AUTONOMY, sev,
                               f"{label.capitalize()} raised from {o} to {n}: the agent can take "
                               "more steps on its own before stopping.", o, n))
        else:
            sev = _S.SIGNIFICANT if ratio <= 1 / 3 else _S.MINOR if ratio <= 0.8 else _S.COSMETIC
            out.append(_impact(_D.ERROR_HANDLING, sev,
                               f"{label.capitalize()} lowered from {o} to {n}: long tasks may hit "
                               "the limit and stop before finishing.", o, n))
    return out


def _num(v) -> float:
    try:
        return float(v)
    except (TypeError, ValueError):
        return 0.0


def _tool_choice_change(old: str, new: str) -> List[DimensionImpact]:
    o, n = old or "auto", new or "auto"
    if o == n:
        return []
    forcing = {"required"} | ({n} if n.startswith("tool:") else set())
    if n in forcing or n == "none" or o == "none" or (o.startswith("tool:") and n.startswith("tool:")):
        sev = _S.SIGNIFICANT
    else:
        sev = _S.MINOR
    desc = {
        "auto": "the model decides whether to call a tool",
        "none": "the model can't call tools",
        "required": "the model must call a tool every turn",
    }.get(n, f"the model is forced to call {n.split(':', 1)[-1]}")
    return [_impact(_D.TOOLS_CAPABILITY, sev, f"tool_choice changed from {o} to {n}: {desc}.", o, n)]


def _is_structured(schema: Dict[str, Any]) -> bool:
    return bool(schema) and schema.get("type") not in (None, "text")


def _output_schema_change(old: Dict[str, Any], new: Dict[str, Any]) -> List[DimensionImpact]:
    if old == new:
        return []
    os_, ns = _is_structured(old), _is_structured(new)
    if not os_ and not ns:
        return []
    name_o, name_n = old.get("name", old.get("type", "")), new.get("name", new.get("type", ""))
    if os_ and not ns:
        return [_impact(_D.OUTPUT_FORMAT, _S.SIGNIFICANT,
                        f"Structured output ({name_o}) removed: the agent now returns free text. "
                        "Downstream parsers may break.", name_o, "text")]
    if ns and not os_:
        return [_impact(_D.OUTPUT_FORMAT, _S.SIGNIFICANT,
                        f"Output now constrained to structured output ({name_n}).", "text", name_n)]
    of, nf = old.get("fields"), new.get("fields")
    if isinstance(of, dict) and isinstance(nf, dict):
        added, removed = set(nf) - set(of), set(of) - set(nf)
        if added or removed:
            bits = []
            if added:
                bits.append("added " + ", ".join(sorted(added)))
            if removed:
                bits.append("removed " + ", ".join(sorted(removed)))
            return [_impact(_D.OUTPUT_FORMAT, _S.SIGNIFICANT,
                            f"Output schema fields changed ({'; '.join(bits)}).", sorted(of), sorted(nf))]
        if of != nf:
            return [_impact(_D.OUTPUT_FORMAT, _S.MINOR, "Output schema field types changed.",
                            of, nf)]
        return [_impact(_D.OUTPUT_FORMAT, _S.COSMETIC,
                        f"Output schema renamed from {name_o} to {name_n} (same fields).", name_o, name_n)]
    return [_impact(_D.OUTPUT_FORMAT, _S.MINOR,
                    f"Output schema changed from {name_o} to {name_n}.", name_o, name_n)]


_EFFORT_LEVEL = {"none": 0, "minimal": 0, "low": 1, "medium": 2, "high": 3, "xhigh": 4, "max": 4}


def _reasoning_change(old: Dict[str, Any], new: Dict[str, Any]) -> List[DimensionImpact]:
    if old == new:
        return []
    out = []
    oe, ne = old.get("effort"), new.get("effort")
    if oe != ne and (oe or ne):
        lo = _EFFORT_LEVEL.get(str(oe), 2) if oe else 2  # provider default ~ medium
        ln = _EFFORT_LEVEL.get(str(ne), 2) if ne else 2
        step = abs(ln - lo)
        if step:
            out.append(_impact(_D.TASK_SCOPE, _S.SIGNIFICANT if step >= 2 else _S.MINOR,
                               f"Reasoning effort changed from {oe or 'default'} to {ne or 'default'}: "
                               "answer quality, latency and cost shift.", oe, ne))
    def on(r):
        t = r.get("thinking")
        return t in ("enabled", "adaptive") or (t is None and bool(r.get("budget_tokens")))

    if on(old) != on(new):
        if on(old):
            out.append(_impact(_D.TASK_SCOPE, _S.SIGNIFICANT,
                               "Extended thinking disabled: less deliberate reasoning on hard tasks.",
                               "enabled", "disabled"))
        else:
            out.append(_impact(_D.TASK_SCOPE, _S.MINOR,
                               "Extended thinking enabled: more deliberate reasoning, higher latency.",
                               "disabled", "enabled"))
    elif on(old) and on(new):
        ob, nb = old.get("budget_tokens"), new.get("budget_tokens")
        if ob and nb and ob != nb:
            ratio = nb / max(ob, 1)
            out.append(_impact(_D.TASK_SCOPE, _S.MINOR if (ratio >= 2 or ratio <= 0.5) else _S.COSMETIC,
                               f"Thinking budget changed from {ob} to {nb} tokens.", ob, nb))
    oen, nen = old.get("enabled"), new.get("enabled")
    if oen != nen and (oen is not None or nen is not None):
        out.append(_impact(_D.TASK_SCOPE, _S.MINOR,
                           f"Reasoning mode {'enabled' if nen else 'disabled'}.", oen, nen))
    return out


_CODE_EXEC_LEVEL = {"off": 0, "sandboxed": 1, "local": 2}


def _autonomy_changes(old: Dict[str, Any], new: Dict[str, Any]) -> List[DimensionImpact]:
    if old == new:
        return []
    out = []
    for key in sorted(set(old) | set(new)):
        o, n = old.get(key), new.get(key)
        if o == n:
            continue
        if key == "allow_delegation":
            if n and not o:
                out.append(_impact(_D.AUTONOMY, _S.SIGNIFICANT,
                                   "Delegation enabled: the agent can now hand work to other agents "
                                   "on its own.", o, n))
            elif o and not n:
                out.append(_impact(_D.TASK_SCOPE, _S.MINOR, "Delegation disabled.", o, n))
        elif key == "allow_code_execution":
            if n and not o:
                out.append(_impact(_D.SAFETY, _S.SIGNIFICANT,
                                   "Code execution enabled: the agent can run code it writes.", o, n))
                out.append(_impact(_D.TOOLS_CAPABILITY, _S.SIGNIFICANT,
                                   "Agent gains a code-execution capability.", o, n))
            elif o and not n:
                out.append(_impact(_D.TOOLS_CAPABILITY, _S.SIGNIFICANT,
                                   "Code execution disabled.", o, n))
        elif key == "code_execution":
            lo, ln = _CODE_EXEC_LEVEL.get(str(o), 0), _CODE_EXEC_LEVEL.get(str(n), 0)
            if ln > lo:
                out.append(_impact(_D.SAFETY, _S.SIGNIFICANT,
                                   f"Code execution changed from {o or 'off'} to {n}: generated code "
                                   f"{'runs on the host, unsandboxed' if n == 'local' else 'can now run'}.",
                                   o, n))
                if lo == 0:
                    out.append(_impact(_D.TOOLS_CAPABILITY, _S.SIGNIFICANT,
                                       "Agent gains a code-execution capability.", o, n))
            elif ln < lo:
                sev = _S.SIGNIFICANT if ln == 0 else _S.MINOR
                out.append(_impact(_D.TOOLS_CAPABILITY, sev,
                                   f"Code execution changed from {o} to {n or 'off'}.", o, n))
        elif key == "code_execution_mode":
            if str(n) == "unsafe":
                out.append(_impact(_D.SAFETY, _S.SIGNIFICANT,
                                   "Code execution mode set to 'unsafe' (no sandbox).", o, n))
            else:
                out.append(_impact(_D.SAFETY, _S.MINOR,
                                   f"Code execution mode changed from {o} to {n}.", o, n))
        elif key == "process":
            if str(n) == "hierarchical":
                out.append(_impact(_D.AUTONOMY, _S.SIGNIFICANT,
                                   "Crew process is now hierarchical: a manager agent decides who "
                                   "does what.", o, n))
            else:
                out.append(_impact(_D.AUTONOMY, _S.MINOR,
                                   f"Crew process changed from {o} to {n}.", o, n))
        elif key == "handle_parsing_errors":
            out.append(_impact(_D.ERROR_HANDLING, _S.MINOR,
                               f"Parsing-error handling changed from {o} to {n}.", o, n))
        elif key == "checkpointer":
            out.append(_impact(_D.MEMORY_POLICY, _S.MINOR,
                               f"Conversation state checkpointing {'enabled' if n else 'disabled'}.", o, n))
        elif key == "parallel_tool_calls":
            out.append(_impact(_D.TOOLS_CAPABILITY, _S.MINOR,
                               f"Parallel tool calls {'enabled' if n else 'disabled'}.", o, n))
        else:
            out.append(_impact(_D.AUTONOMY, _S.MINOR,
                               f"Agent setting {key} changed from {o} to {n}.", o, n))
    return out


def _workflow_changes(old: Dict[str, Any], new: Dict[str, Any]) -> List[DimensionImpact]:
    if old == new:
        return []
    out = []
    on, nn = set(old.get("nodes") or []), set(new.get("nodes") or [])
    for node in sorted(nn - on):
        out.append(_impact(_D.TASK_SCOPE, _S.SIGNIFICANT, f"Graph node '{node}' added.", "(none)", node))
    for node in sorted(on - nn):
        out.append(_impact(_D.TASK_SCOPE, _S.SIGNIFICANT, f"Graph node '{node}' removed.", node, "(removed)"))
    oe, ne = set(old.get("edges") or []), set(new.get("edges") or [])
    if oe != ne:
        gated = [e for e in oe - ne if any(w in e.lower() for w in ("human", "review", "approv"))]
        sev = _S.SIGNIFICANT if gated else _S.MINOR
        bits = []
        if ne - oe:
            bits.append("added " + ", ".join(sorted(ne - oe)))
        if oe - ne:
            bits.append("removed " + ", ".join(sorted(oe - ne)))
        out.append(_impact(_D.AUTONOMY, sev, f"Control flow between graph nodes changed ({'; '.join(bits)}).",
                           sorted(oe), sorted(ne)))
    ot, nt = old.get("tasks") or [], new.get("tasks") or []
    if ot != nt:
        if set(ot) != set(nt):
            out.append(_impact(_D.TASK_SCOPE, _S.SIGNIFICANT, "Crew task list changed.", ot, nt))
        else:
            out.append(_impact(_D.TASK_SCOPE, _S.MINOR, "Crew task order changed.", ot, nt))
    oa, na = old.get("agents") or [], new.get("agents") or []
    if set(oa) != set(na):
        out.append(_impact(_D.TASK_SCOPE, _S.MINOR, "Crew members changed.", oa, na))
    for key, dim, what in (("agent", _D.TASK_SCOPE, "Executing agent"),
                           ("context", _D.KNOWLEDGE_SCOPE, "Task context")):
        o, n = old.get(key), new.get(key)
        if o != n:
            out.append(_impact(dim, _S.MINOR, f"{what} changed from {o} to {n}.", o, n))
    return out
