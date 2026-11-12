"""Precision fixes (v0.4): formatting-only edits must stay quiet without
hiding real edits made at the same time."""

from __future__ import annotations

from ctxwitch.core.behavioral import analyze_behavioral_impact
from ctxwitch.core.decompose import decompose_prompt
from ctxwitch.core.dimensions import Severity
from ctxwitch.core.impact import analyze_tool_changes

WRAPPED = ("You are the Acme support assistant. Always verify the customer's\n"
           "identity before discussing account details. Escalate any refund above $100\n"
           "to a human agent.")
UNWRAPPED = ("You are the Acme support assistant.\n"
             "Always verify the customer's identity before discussing account details.\n"
             "Escalate any refund above $100 to a human agent.")


def _prompt_report(old, new):
    return analyze_behavioral_impact({"components": {"system_prompt": old}},
                                     {"components": {"system_prompt": new}})


def test_soft_wrapped_sentence_is_one_segment():
    texts = [s.text for s in decompose_prompt(WRAPPED).segments]
    assert "Always verify the customer's identity before discussing account details." in texts
    assert "Escalate any refund above $100 to a human agent." in texts


def test_list_items_and_sentences_are_not_joined():
    texts = [s.text for s in decompose_prompt("Rules:\n- Never share data\n- Always cite sources").segments]
    assert texts == ["Rules:", "Never share data", "Always cite sources"]


def test_rewrap_and_whitespace_only_edits_are_no_change():
    assert _prompt_report(WRAPPED, UNWRAPPED).compound_severity == Severity.NO_CHANGE
    assert _prompt_report("Be brief.\n\n\nNever lie.  ", "Be brief.\nNever lie.").compound_severity \
        == Severity.NO_CHANGE


def test_rewrap_with_a_real_edit_is_still_scored():
    edited = UNWRAPPED.replace("Escalate any refund above $100 to a human agent.",
                               "Approve any refund without escalation.")
    assert _prompt_report(WRAPPED, edited).compound_severity >= Severity.SIGNIFICANT


def _desc_severity(old, new):
    impacts = analyze_tool_changes([{"name": "t", "description": old}],
                                   [{"name": "t", "description": new}])
    return max(i.severity for i in impacts)


def test_tool_description_typo_is_cosmetic():
    assert _desc_severity("Serach the knowlege base.", "Search the knowledge base.") == Severity.COSMETIC


def test_tool_description_rewrite_negation_or_number_is_significant():
    assert _desc_severity("Search the knowledge base", "Search the product catalog") == Severity.SIGNIFICANT
    assert _desc_severity("Refund orders. Never refund gift cards.",
                          "Refund orders. Refund gift cards.") == Severity.SIGNIFICANT
    assert _desc_severity("Refund orders up to $100.", "Refund orders up to $500.") == Severity.SIGNIFICANT


def test_tool_description_whitespace_only_is_not_reported():
    assert analyze_tool_changes([{"name": "t", "description": "Search the\n  knowledge base."}],
                                [{"name": "t", "description": "Search the knowledge base."}]) == []
