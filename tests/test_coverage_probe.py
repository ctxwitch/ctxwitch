"""Regression guard for the v0.4 coverage probe (tests/coverage_probe/).

The probe is a measurement (run_probe.py prints the full scorecard against any
checkout). This test pins the v0.4 result so a later change can't silently
lose coverage or start flagging no-op edits.
"""

from __future__ import annotations

import importlib.util
from pathlib import Path

from ctxwitch.extract import diff_code

_DIR = Path(__file__).parent / "coverage_probe"


def _load(name):
    spec = importlib.util.spec_from_file_location(f"_probe_{name}", _DIR / f"{name}.py")
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


def _results():
    cases, runner = _load("cases"), _load("run_probe")
    return [runner.run_case(c, diff_code) for c in cases.CASES]


def test_negative_probe_cases_stay_quiet():
    loud = [r["id"] for r in _results() if r["negative"] and not r["passed"]]
    assert loud == [], f"no-op edits flagged: {loud}"


def test_positive_probe_cases_are_detected():
    missed = [f"{r['id']}: {r['why']}" for r in _results() if not r["negative"] and not r["passed"]]
    assert missed == [], "probe regressions:\n" + "\n".join(missed)
