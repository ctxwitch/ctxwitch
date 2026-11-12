"""Couldn't-read status on BehavioralReport (report model only).

A changed-but-unreadable field must be reported explicitly (report.unresolved /
report.unreadable) instead of collapsing into a silent "No Change" — without
touching the severity enum or what a severity means.
"""

from __future__ import annotations

from ctxwitch.core.behavioral import format_behavioral_report
from ctxwitch.core.dimensions import (
    BehavioralReport,
    Dimension,
    Severity,
    UnresolvedChange,
)

# ── report model ────────────────────────────────────────────────────────────


def test_report_defaults_are_readable():
    report = BehavioralReport()
    report.compute_compound_severity()
    assert report.unreadable is False
    assert report.unresolved == []
    assert report.unreadable_fields == []
    assert report.unreadable_reason == ""
    assert report.status == "no_change"


def test_attach_unresolved_sets_status_and_summary_without_touching_severity():
    from ctxwitch.core.behavioral import analyze_behavioral_impact

    report = analyze_behavioral_impact({}, {})
    report.attach_unresolved([UnresolvedChange(
        field="system_prompt", reason="Couldn't read the system prompt.",
    )])
    assert report.compound_severity == Severity.NO_CHANGE
    assert report.unreadable is True
    assert report.status == "couldnt_read"
    assert report.unreadable_fields == ["system_prompt"]
    assert "couldn't read 1 changed field" in report.summary
    assert any(d.startswith("[Couldn't read]") for d in report.details)
    assert "Couldn't read" in format_behavioral_report(report)


def test_status_when_readable_and_unreadable_changes_coexist():
    from ctxwitch.core.behavioral import analyze_behavioral_impact

    report = analyze_behavioral_impact(
        {"components": {"temperature": 0.1}}, {"components": {"temperature": 0.9}}
    )
    report.attach_unresolved([UnresolvedChange(field="model", reason="x",
                                               dimensions=[Dimension.TASK_SCOPE])])
    assert report.compound_severity >= Severity.SIGNIFICANT
    assert report.status == "changed+couldnt_read"
    assert report.unreadable_dimensions == [Dimension.TASK_SCOPE]
    assert report.unresolved[0].to_dict()["dimensions"] == ["task_scope"]
