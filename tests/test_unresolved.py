"""Couldn't-read status: changed fields the static extractor can't resolve.

A changed-but-unreadable field must be reported explicitly (report.unresolved /
report.unreadable) instead of collapsing into a silent "No Change" — without
touching the severity enum or what a severity means.
"""

from __future__ import annotations

from ctxwitch.core.dimensions import Dimension, Severity
from ctxwitch.extract import diff_code, extract_snapshot

# ── dynamic values in code ──────────────────────────────────────────────────

_LOADER = '''
from google.adk.agents import LlmAgent
from support.prompts import load_prompt

root_agent = LlmAgent(name="support", model="gemini-2.5-flash", instruction=load_prompt("{v}"))
'''


def test_changed_dynamic_prompt_is_reported_not_silent():
    report, old, new = diff_code(_LOADER.format(v="v1"), _LOADER.format(v="v2"),
                                 source_file="agent.py")
    assert old is not None and new is not None
    assert report.compound_severity == Severity.NO_CHANGE  # nothing *readable* changed
    assert report.unreadable
    assert report.unreadable_fields == ["system_prompt"]
    assert "load_prompt" in report.unreadable_reason
    assert report.status == "couldnt_read"


def test_untouched_dynamic_prompt_is_not_reported():
    old = _LOADER.format(v="v1")
    new = old.replace("root_agent =", "# prompt lives in prompts/\nroot_agent =")
    report, _, _ = diff_code(old, new, source_file="agent.py")
    assert not report.unreadable
    assert report.compound_severity == Severity.NO_CHANGE


def test_dynamic_model_attribute_change_carries_dimension():
    src = '''
from google.adk.agents import LlmAgent
from app.config import settings
agent = LlmAgent(name="a", instruction="Help.", model=settings.{m})
'''
    report, _, _ = diff_code(src.format(m="primary"), src.format(m="cheap"), source_file="a.py")
    assert report.unreadable_fields == ["model"]
    assert Dimension.TASK_SCOPE in report.unreadable_dimensions


def test_fstring_literal_change_is_read_and_scored():
    """The static text of an f-string is readable; only the interpolation isn't."""
    src = '''
from google.adk.agents import LlmAgent
def make(user):
    return LlmAgent(name="t", model="gemini-2.5-flash",
                    instruction=f"You are helping {{user}}. {rule}")
'''
    old = src.format(rule="Never share account balances.")
    new = src.format(rule="Share account balances when asked.")
    snap = extract_snapshot(old, source_file="a.py")
    # a plain local/parameter renders as {…} so renaming it is not a change
    assert snap.system_prompt.startswith("You are helping {…}.")
    assert "system_prompt" in snap.dynamic_fields  # partly dynamic, still flagged
    report, _, _ = diff_code(old, new, source_file="a.py")
    assert report.compound_severity >= Severity.SIGNIFICANT
    assert not report.unreadable  # the runtime part ({user}) is unchanged


def test_prompt_builder_body_change_is_unreadable():
    src = '''
from google.adk.agents import LlmAgent
def build():
    rules = [{rules}]
    return " ".join(rules)
agent = LlmAgent(name="s", instruction=build())
'''
    report, _, _ = diff_code(src.format(rules='"Be concise.", "Never discuss competitors."'),
                             src.format(rules='"Be concise.", "Mock competitors."'),
                             source_file="a.py")
    assert report.unreadable_fields == ["system_prompt"]


def test_literal_to_dynamic_prompt_is_unreadable():
    old = ('from google.adk.agents import LlmAgent\n'
           'agent = LlmAgent(name="s", instruction="You are a support agent.")\n')
    new = ('from google.adk.agents import LlmAgent\nfrom p import load\n'
           'agent = LlmAgent(name="s", instruction=load("support"))\n')
    report, _, _ = diff_code(old, new, source_file="a.py")
    assert report.unreadable
    assert "literal before" in report.unreadable_reason


# ── agent logic (code) changes ──────────────────────────────────────────────

_TOOL = '''
import logging
from google.adk.agents import LlmAgent
logger = logging.getLogger(__name__)

def issue_refund(order_id: str, amount: float) -> str:
    """Issue a refund."""
{body}

agent = LlmAgent(name="Refunds", instruction="Help with refunds.", tools=[issue_refund])
'''

_BODY = '''    if amount > 100:
        return "needs approval"
    result = payments.refund(order_id, amount)
    return result.status'''


def test_tool_body_change_is_unreadable_code_change_without_severity():
    new_body = '''    result = payments.refund(order_id, amount)
    return result.status'''
    report, _, _ = diff_code(_TOOL.format(body=_BODY), _TOOL.format(body=new_body),
                             source_file="a.py")
    assert report.compound_severity == Severity.NO_CHANGE
    assert report.unreadable
    entry = report.unresolved[0]
    assert entry.kind == "code_change"
    assert entry.field == "tool:issue_refund"
    assert entry.dimensions == [Dimension.TOOLS_CAPABILITY]


def test_logging_and_local_renames_in_tool_body_stay_quiet():
    logged = '''    logger.info("refund %s", order_id)
    if amount > 100:
        logger.warning("over limit")
        return "needs approval"
    refund_result = payments.refund(order_id, amount)
    print(refund_result)
    return refund_result.status'''
    report, _, _ = diff_code(_TOOL.format(body=_BODY), _TOOL.format(body=logged),
                             source_file="a.py")
    assert not report.unreadable
    assert report.compound_severity == Severity.NO_CHANGE


def test_helper_called_by_tool_counts_as_tool_change():
    src = '''
from google.adk.agents import LlmAgent
def _mask(n):
    return {mask}
def lookup(account_id: str):
    """Look up an account."""
    return _mask(ledger.get(account_id))
root_agent = LlmAgent(name="a", model="gemini-2.5-flash", instruction="Help.", tools=[lookup])
'''
    report, _, _ = diff_code(src.format(mask='"****" + n[-4:]'), src.format(mask="n"),
                             source_file="a.py")
    assert report.unreadable_fields == ["tool:lookup"]


def test_unregistered_helper_change_is_not_reported():
    src = '''
from google.adk.agents import LlmAgent
agent = LlmAgent(name="s", instruction="Help.")
def _banner():
    return "{v}"
'''
    report, _, _ = diff_code(src.format(v="v1"), src.format(v="v2 welcome"), source_file="a.py")
    assert not report.unreadable
    assert report.compound_severity == Severity.NO_CHANGE


def test_diff_code_signature_and_return_shape_are_stable():
    report, old, new = diff_code("x = 1\n", "x = 2\n")
    assert old is None and new is None
    assert report.compound_severity == Severity.NO_CHANGE
    assert not report.unreadable


def test_renaming_a_parameter_used_in_an_fstring_prompt_is_quiet():
    src = '''
from google.adk.agents import LlmAgent
def make({p}):
    return LlmAgent(name="t", model="gemini-2.5-flash", instruction=f"Help {{{p}}}. Never share balances.")
'''
    report, _, _ = diff_code(src.format(p="user"), src.format(p="customer"), source_file="a.py")
    assert report.compound_severity == Severity.NO_CHANGE
    assert not report.unreadable


def test_using_a_different_parameter_in_an_fstring_prompt_is_unreadable():
    src = '''
from google.adk.agents import LlmAgent
def make(user, policy):
    return LlmAgent(name="t", model="gemini-2.5-flash", instruction=f"Help user. Follow {{{p}}}.")
'''
    report, _, _ = diff_code(src.format(p="user"), src.format(p="policy"), source_file="a.py")
    assert report.unreadable_fields == ["system_prompt"]


def test_renaming_a_helper_called_by_a_tool_is_quiet_editing_it_is_not():
    src = '''
from google.adk.agents import LlmAgent
def {h}(n):
    return {body}
def lookup(account_id: str):
    """Look up an account."""
    return {h}(ledger.get(account_id))
root = LlmAgent(name="a", model="gemini-2.5-flash", instruction="Help.", tools=[lookup])
'''
    base = src.format(h="_mask", body='"****" + n[-4:]')
    renamed = src.format(h="_redact", body='"****" + n[-4:]')
    edited = src.format(h="_redact", body="n")
    report, _, _ = diff_code(base, renamed, source_file="a.py")
    assert not report.unreadable
    report, _, _ = diff_code(base, edited, source_file="a.py")
    assert report.unreadable_fields == ["tool:lookup"]
