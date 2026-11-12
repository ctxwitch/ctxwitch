"""Control-loop scoring (v0.4): HITL gates, MCP servers, handoffs, limits,
tool_choice, structured output, reasoning, autonomy switches, graph flow,
destructive tools."""

from __future__ import annotations

import pytest

from ctxwitch.core.behavioral import analyze_behavioral_impact
from ctxwitch.core.dimensions import Dimension, Severity
from ctxwitch.core.impact import analyze_control_loop_changes, is_destructive_tool
from ctxwitch.extract import diff_code


def _score(old: dict, new: dict):
    return analyze_behavioral_impact({"components": old}, {"components": new})


def _dims(report):
    return {i.dimension: i.severity for i in report.changed_dimensions}


def test_witch_yaml_contexts_without_control_fields_are_unaffected():
    assert analyze_control_loop_changes({"system_prompt": "x"}, {"system_prompt": "x"}) == []


# ── human in the loop ───────────────────────────────────────────────────────


def test_removing_interrupt_before_tools_is_breaking():
    r = _score({"hitl": {"interrupt_before": ["tools"]}}, {})
    assert _dims(r)[Dimension.AUTONOMY] == Severity.BREAKING


def test_removing_gate_on_one_ordinary_node_is_significant_and_adding_is_minor():
    r = _score({"hitl": {"interrupt_before": ["summarize"]}}, {})
    assert _dims(r)[Dimension.AUTONOMY] == Severity.SIGNIFICANT
    r = _score({}, {"hitl": {"interrupt_before": ["send_email"]}})
    assert _dims(r)[Dimension.AUTONOMY] == Severity.MINOR


def test_removing_approval_on_destructive_tool_is_breaking():
    tools = [{"name": "delete_file", "description": ""}]
    r = _score({"tool_definitions": tools, "hitl": {"approval_tools": ["delete_file"]}},
               {"tool_definitions": tools})
    assert _dims(r)[Dimension.AUTONOMY] == Severity.BREAKING


@pytest.mark.parametrize("old, new, sev", [
    ("ALWAYS", "NEVER", Severity.BREAKING),
    ("ALWAYS", "TERMINATE", Severity.SIGNIFICANT),
    ("NEVER", "ALWAYS", Severity.MINOR),
])
def test_human_input_mode(old, new, sev):
    r = _score({"hitl": {"human_input_mode": old}}, {"hitl": {"human_input_mode": new}})
    assert _dims(r)[Dimension.AUTONOMY] == sev


@pytest.mark.parametrize("old, new, sev", [
    ("default", "bypassPermissions", Severity.BREAKING),
    ("default", "acceptEdits", Severity.SIGNIFICANT),
    ("acceptEdits", "plan", Severity.MINOR),
])
def test_permission_mode(old, new, sev):
    r = _score({"hitl": {"permission_mode": old}}, {"hitl": {"permission_mode": new}})
    assert _dims(r)[Dimension.AUTONOMY] == sev


def test_task_human_input_removed_is_significant():
    r = _score({"hitl": {"human_input": True}}, {"hitl": {"human_input": False}})
    assert _dims(r)[Dimension.AUTONOMY] == Severity.SIGNIFICANT


# ── MCP ─────────────────────────────────────────────────────────────────────


def test_mcp_server_added_and_approval_dropped():
    srv = {"name": "deploy", "target": "https://mcp.internal/deploy"}
    r = _score({}, {"mcp_servers": [srv]})
    assert _dims(r)[Dimension.TOOLS_CAPABILITY] == Severity.SIGNIFICANT
    r = _score({"mcp_servers": [{**srv, "require_approval": "always"}]},
               {"mcp_servers": [{**srv, "require_approval": "never"}]})
    assert _dims(r)[Dimension.AUTONOMY] == Severity.BREAKING
    r = _score({"mcp_servers": [{**srv, "require_approval": "never"}]},
               {"mcp_servers": [{**srv, "require_approval": "always"}]})
    assert _dims(r)[Dimension.AUTONOMY] == Severity.MINOR


def test_mcp_server_retargeted():
    r = _score({"mcp_servers": [{"name": "fs", "target": "npx fs /srv/data"}]},
               {"mcp_servers": [{"name": "fs", "target": "npx fs /"}]})
    assert _dims(r)[Dimension.TOOLS_CAPABILITY] == Severity.SIGNIFICANT


# ── handoffs, limits, tool_choice ───────────────────────────────────────────


def test_handoffs_added_and_removed():
    assert _dims(_score({"handoffs": ["Billing"]}, {"handoffs": ["Billing", "Closure"]}))[
        Dimension.TASK_SCOPE] == Severity.SIGNIFICANT
    assert _dims(_score({"handoffs": ["Billing", "Refunds"]}, {"handoffs": ["Billing"]}))[
        Dimension.TASK_SCOPE] == Severity.SIGNIFICANT


@pytest.mark.parametrize("old, new, dim, sev", [
    (5, 50, Dimension.AUTONOMY, Severity.SIGNIFICANT),
    (10, 20, Dimension.AUTONOMY, Severity.MINOR),
    (10, 12, Dimension.AUTONOMY, Severity.COSMETIC),
    (30, 5, Dimension.ERROR_HANDLING, Severity.SIGNIFICANT),
    (10, None, Dimension.AUTONOMY, Severity.SIGNIFICANT),   # explicitly unlimited
])
def test_step_limits(old, new, dim, sev):
    r = _score({"limits": {"max_turns": old}}, {"limits": {"max_turns": new}})
    assert _dims(r)[dim] == sev


def test_limit_newly_set_is_minor_and_retries_are_error_handling():
    assert _dims(_score({}, {"limits": {"recursion_limit": 100}}))[Dimension.AUTONOMY] == Severity.MINOR
    assert _dims(_score({"limits": {"retries": 1}}, {"limits": {"retries": 3}}))[
        Dimension.ERROR_HANDLING] == Severity.MINOR


@pytest.mark.parametrize("old, new, sev", [
    ("auto", "required", Severity.SIGNIFICANT),
    ("", "none", Severity.SIGNIFICANT),
    ("required", "auto", Severity.MINOR),
    ("", "auto", None),  # default is auto
])
def test_tool_choice(old, new, sev):
    r = _score({"tool_choice": old}, {"tool_choice": new})
    assert _dims(r).get(Dimension.TOOLS_CAPABILITY) == sev


# ── output, reasoning, autonomy switches ────────────────────────────────────


def test_structured_output_add_remove_and_rename():
    schema = {"type": "class", "name": "Ticket", "fields": {"category": "str"}}
    assert _dims(_score({"output_schema": schema}, {}))[Dimension.OUTPUT_FORMAT] == Severity.SIGNIFICANT
    assert _dims(_score({}, {"output_schema": {"type": "json_object"}}))[
        Dimension.OUTPUT_FORMAT] == Severity.SIGNIFICANT
    renamed = {**schema, "name": "TicketV2"}
    assert _dims(_score({"output_schema": schema}, {"output_schema": renamed}))[
        Dimension.OUTPUT_FORMAT] == Severity.COSMETIC
    widened = {**schema, "fields": {"category": "str", "refund_ok": "bool"}}
    assert _dims(_score({"output_schema": schema}, {"output_schema": widened}))[
        Dimension.OUTPUT_FORMAT] == Severity.SIGNIFICANT


def test_reasoning_effort_and_thinking():
    assert _dims(_score({"reasoning": {"effort": "low"}}, {"reasoning": {"effort": "high"}}))[
        Dimension.TASK_SCOPE] == Severity.SIGNIFICANT
    assert _dims(_score({"reasoning": {"effort": "low"}}, {"reasoning": {"effort": "medium"}}))[
        Dimension.TASK_SCOPE] == Severity.MINOR
    on = {"reasoning": {"thinking": "enabled", "budget_tokens": 8000}}
    assert _dims(_score(on, {}))[Dimension.TASK_SCOPE] == Severity.SIGNIFICANT
    assert _dims(_score({}, on))[Dimension.TASK_SCOPE] == Severity.MINOR


def test_code_execution_and_delegation():
    r = _score({"autonomy": {"allow_code_execution": False}}, {"autonomy": {"allow_code_execution": True}})
    assert _dims(r)[Dimension.SAFETY] == Severity.SIGNIFICANT
    r = _score({"autonomy": {"code_execution": "sandboxed"}}, {"autonomy": {"code_execution": "local"}})
    assert _dims(r)[Dimension.SAFETY] == Severity.SIGNIFICANT
    r = _score({"autonomy": {"allow_delegation": False}}, {"autonomy": {"allow_delegation": True}})
    assert _dims(r)[Dimension.AUTONOMY] == Severity.SIGNIFICANT


def test_graph_edge_around_review_is_significant():
    old = {"workflow": {"nodes": ["a", "human_review"], "edges": ["a->human_review"]}}
    new = {"workflow": {"nodes": ["a", "human_review"], "edges": ["a->END"]}}
    assert _dims(_score(old, new))[Dimension.AUTONOMY] == Severity.SIGNIFICANT


# ── destructive tools ───────────────────────────────────────────────────────


@pytest.mark.parametrize("name, expected", [
    ("drop_table", True), ("deleteUser", True), ("run_shell_command", True),
    ("transfer_funds", True), ("issue_refund", True),
    ("transfer_call", False), ("display_payload", False), ("get_executive_summary", False),
    ("list_deleted_items", False), ("search_kb", False), ("send_email", False),
])
def test_destructive_tool_heuristic(name, expected):
    assert is_destructive_tool(name) is expected


def test_destructive_tool_added_raises_safety_ordinary_tool_does_not():
    r = _score({"tool_definitions": []}, {"tool_definitions": [{"name": "drop_table"}]})
    assert _dims(r)[Dimension.SAFETY] == Severity.SIGNIFICANT
    r = _score({"tool_definitions": []}, {"tool_definitions": [{"name": "get_forecast"}]})
    assert Dimension.SAFETY not in _dims(r)
    assert is_destructive_tool("archive", "Permanently removes the record.")


# ── end to end through code ─────────────────────────────────────────────────


def test_langgraph_interrupt_removed_end_to_end():
    src = '''
from langgraph.prebuilt import create_react_agent
def delete_record(rid: str) -> str:
    """Delete a record."""
    return ""
agent = create_react_agent(model="openai:gpt-4.1", tools=[delete_record], prompt="Manage records."{extra})
'''
    report, _, _ = diff_code(src.format(extra=', interrupt_before=["tools"]'), src.format(extra=""),
                             source_file="g.py")
    assert report.compound_severity == Severity.BREAKING


def test_runner_max_turns_tweak_end_to_end_is_low():
    src = '''
from agents import Agent, Runner
agent = Agent(name="S", instructions="Help.")
def main(q):
    return Runner.run_sync(agent, q, max_turns={n})
'''
    report, _, _ = diff_code(src.format(n=10), src.format(n=12), source_file="m.py")
    assert Severity.COSMETIC <= report.compound_severity <= Severity.MINOR
