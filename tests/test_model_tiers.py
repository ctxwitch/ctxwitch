"""Model tier registry, refreshed for current model families (v0.4)."""

from __future__ import annotations

import pytest

from ctxwitch.core.dimensions import Dimension, Severity
from ctxwitch.core.impact import _model_tier, analyze_model_change


@pytest.mark.parametrize("model, tier", [
    ("claude-fable-5-2", 3), ("claude-opus-5-5", 3), ("claude-opus-4-1", 3),
    ("claude-sonnet-5-5", 2), ("claude-sonnet-4-5", 2), ("claude-3-7-sonnet-latest", 2),
    ("claude-haiku-5-5", 1), ("claude-haiku-4-5", 1), ("claude-3-5-haiku-latest", 0),
    ("us.anthropic.claude-sonnet-4-5-20250929-v1:0", 2),
    ("gpt-5", 3), ("gpt-5.1", 3), ("gpt-5-mini", 2), ("gpt-5-nano", 0), ("o3", 3),
    ("o4-mini", 2), ("gpt-4.1", 2), ("gpt-4.1-mini", 1), ("gpt-4.1-nano", 0),
    ("gemini-3-pro-preview", 3), ("gemini-2.5-pro", 3), ("gemini-2.5-flash", 1),
    ("gemini-2.5-flash-lite", 0), ("gemini-1.5-pro", 2), ("google-gla:gemini-2.5-flash", 1),
])
def test_current_families(model, tier):
    assert _model_tier(model) == tier


def _reasons(impacts):
    return " ".join(i.reason for i in impacts).lower()


def test_newer_generation_of_same_family_is_not_a_downgrade():
    impacts = analyze_model_change("claude-opus-4-1", "claude-opus-5-5")
    assert "downgrad" not in _reasons(impacts)
    assert not any(i.dimension == Dimension.AUTONOMY for i in impacts)
    assert max(i.severity for i in impacts) == Severity.MINOR


@pytest.mark.parametrize("old, new, word", [
    ("claude-sonnet-4-5", "claude-haiku-5-5", "downgrad"),
    ("claude-opus-5-5", "claude-sonnet-5-5", "downgrad"),
    ("claude-sonnet-4-5", "claude-fable-5-2", "upgrad"),
    ("gpt-4o", "gpt-5", "upgrad"),
    ("gemini-2.5-flash", "gemini-2.5-flash-lite", "downgrad"),
])
def test_direction(old, new, word):
    impacts = analyze_model_change(old, new)
    assert word in _reasons(impacts)
    assert max(i.severity for i in impacts) >= Severity.SIGNIFICANT
