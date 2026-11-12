#!/usr/bin/env python3
"""Run the ctxwitch coverage probe against a checkout and print a scorecard.

The probe (tests/coverage_probe/cases.py) is a fixed set of synthetic
before/after agent-file pairs with expected outcomes. This runner imports
`ctxwitch` from the checkout given by --repo (default: the checkout this file
lives in), runs `diff_code` on every pair, and grades the result. It only uses
the public `diff_code(old, new, source_file=...)` entry point plus optional
report attributes, so it runs unchanged against older releases.

Usage (from any directory):
    python3 tests/coverage_probe/run_probe.py
    python3 tests/coverage_probe/run_probe.py --repo /path/to/other/checkout
    python3 tests/coverage_probe/run_probe.py --failures          # only misses
    python3 tests/coverage_probe/run_probe.py --category control_loop
    python3 tests/coverage_probe/run_probe.py --json results.json

Exit code is 0 regardless of the pass rate (it is a measurement, not a gate),
unless the checkout could not be imported.
"""

from __future__ import annotations

import argparse
import importlib.util
import json
import sys
from pathlib import Path
from typing import Any, Dict, List, Tuple

HERE = Path(__file__).resolve().parent
DEFAULT_REPO = HERE.parents[1]

SEVERITIES = ["no_change", "cosmetic", "minor", "significant", "breaking"]
SEV_RANK = {name: i for i, name in enumerate(SEVERITIES)}


def _load_cases(name: str = "cases"):
    spec = importlib.util.spec_from_file_location(f"ctxwitch_probe_{name}", HERE / f"{name}.py")
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)  # type: ignore[union-attr]
    return module


def _import_ctxwitch(repo: Path):
    """Import ctxwitch from `repo`, refusing to silently use another copy."""
    for name in list(sys.modules):
        if name == "ctxwitch" or name.startswith("ctxwitch."):
            del sys.modules[name]
    sys.path.insert(0, str(repo))
    import ctxwitch  # noqa: WPS433

    origin = Path(ctxwitch.__file__).resolve()
    if repo.resolve() not in origin.parents:
        raise SystemExit(f"ctxwitch imported from {origin}, not from {repo}")
    from ctxwitch.extract import diff_code  # noqa: WPS433

    return ctxwitch, diff_code


# ── reading a report (tolerant of older versions) ───────────────────────────


def _dim_name(d: Any) -> str:
    return str(getattr(d, "value", d))


def _unreadable_info(report) -> Tuple[bool, List[str], List[str]]:
    """(flag, fields, dimensions) from report.unresolved, if the version has it."""
    entries = list(getattr(report, "unresolved", None) or [])
    flag = bool(getattr(report, "unreadable", bool(entries)))
    fields = [str(getattr(e, "field", e)) for e in entries]
    dims: List[str] = []
    for e in entries:
        for d in getattr(e, "dimensions", None) or []:
            if _dim_name(d) not in dims:
                dims.append(_dim_name(d))
    return flag, fields, dims


def run_case(case: Dict[str, Any], diff_code) -> Dict[str, Any]:
    out: Dict[str, Any] = {"id": case["id"], "category": case["category"],
                           "expect": case["expect"], "negative": case["negative"]}
    try:
        report, _old, _new = diff_code(case["old"], case["new"], source_file=case["file"])
    except Exception as exc:  # a crash is a miss, never a pass
        out.update(severity="error", sev_rank=-1, dims={}, unreadable=False,
                   unreadable_fields=[], unreadable_dims=[], passed=False,
                   why=f"crashed: {type(exc).__name__}: {exc}")
        return out

    sev_rank = int(report.compound_severity)
    changed = {
        _dim_name(i.dimension): int(i.severity)
        for i in report.impacts if int(i.severity) > 0
    }
    reasons = " | ".join(
        str(i.reason) for i in report.impacts if int(i.severity) > 0
    ).lower()
    flag, fields, udims = _unreadable_info(report)
    out.update(severity=SEVERITIES[sev_rank], sev_rank=sev_rank, dims=changed,
               unreadable=flag, unreadable_fields=fields, unreadable_dims=udims)
    out["passed"], out["why"] = grade(case, sev_rank, changed, reasons, flag, udims)
    return out


def grade(case, sev, changed, reasons, unreadable, udims) -> Tuple[bool, str]:
    expect = case["expect"]
    min_sev = SEV_RANK[case["min_severity"]]
    max_sev = SEV_RANK[case["max_severity"]] if case["max_severity"] else None
    dims = case["dims"]
    dim_floor = min(min_sev, SEV_RANK["minor"])

    def dims_ok() -> bool:
        return not dims or any(changed.get(d, 0) >= max(dim_floor, 1) for d in dims)

    def text_ok() -> Tuple[bool, str]:
        for t in case["require_text"]:
            if t.lower() not in reasons:
                return False, f"reason lacks '{t}'"
        for t in case["forbid_text"]:
            if t.lower() in reasons:
                return False, f"reason contains '{t}'"
        return True, ""

    if expect == "quiet":
        if unreadable:
            return False, "claimed couldn't-read on a no-op edit"
        if sev > max_sev:
            return False, f"severity {SEVERITIES[sev]} > {SEVERITIES[max_sev]}"
        return True, ""

    if expect == "unreadable":
        if not unreadable:
            return False, "no couldn't-read signal"
        if dims and not any(d in udims for d in dims):
            return False, f"couldn't-read dims {udims} miss {dims}"
        if max_sev is not None and sev > max_sev:
            return False, f"guessed severity {SEVERITIES[sev]}"
        return True, ""

    scored = sev >= min_sev and (max_sev is None or sev <= max_sev)
    if expect == "flagged" and unreadable and not scored:
        return True, "(couldn't-read)"
    if sev < min_sev:
        return False, f"severity {SEVERITIES[sev]} < {SEVERITIES[min_sev]}"
    if max_sev is not None and sev > max_sev:
        return False, f"severity {SEVERITIES[sev]} > {SEVERITIES[max_sev]}"
    if not dims_ok():
        return False, f"dims {sorted(changed)} miss {dims}"
    ok, why = text_ok()
    return ok, why


# ── reporting ───────────────────────────────────────────────────────────────


def summarize(results: List[Dict[str, Any]], categories: List[str]) -> Dict[str, Any]:
    def block(rows):
        pos = [r for r in rows if not r["negative"]]
        neg = [r for r in rows if r["negative"]]
        return {
            "cases": len(rows),
            "passed": sum(r["passed"] for r in rows),
            "positives": len(pos),
            "positives_passed": sum(r["passed"] for r in pos),
            "negatives": len(neg),
            "negatives_quiet": sum(r["passed"] for r in neg),
            "negatives_strict_no_change": sum(
                1 for r in neg if r["sev_rank"] == 0 and not r["unreadable"]
            ),
        }

    by_cat = {c: block([r for r in results if r["category"] == c]) for c in categories}
    return {"overall": block(results), "by_category": by_cat}


def _pct(a: int, b: int) -> str:
    return f"{a}/{b} ({(100.0 * a / b) if b else 0:.0f}%)"


def print_table(results, summary, failures_only: bool, label: str) -> None:
    print(f"\nctxwitch coverage probe — {label}\n")
    hdr = f"{'case':<46} {'expect':<10} {'got':<12} {'unread':<6} {'ok':<4} detail"
    print(hdr)
    print("-" * len(hdr))
    for r in results:
        if failures_only and r["passed"]:
            continue
        dims = ",".join(f"{d}:{SEVERITIES[s][:3]}" for d, s in sorted(r["dims"].items()))
        detail = r["why"] or ""
        extra = dims if r["expect"] != "quiet" or r["sev_rank"] > 0 else ""
        if r["unreadable"]:
            extra = (extra + " " if extra else "") + "unread=" + ",".join(r["unreadable_fields"])
        print(f"{r['id']:<46} {r['expect']:<10} {r['severity']:<12} "
              f"{'yes' if r['unreadable'] else '-':<6} {'PASS' if r['passed'] else 'FAIL':<4} "
              f"{detail}{' | ' if detail and extra else ''}{extra}")

    print("\nBy category:")
    print(f"  {'category':<15} {'pass':<14} {'positives':<14} {'negatives quiet':<16} strict-NoChange")
    for cat, b in summary["by_category"].items():
        if not b["cases"]:
            continue
        neg = _pct(b["negatives_quiet"], b["negatives"]) if b["negatives"] else "-"
        strict = f"{b['negatives_strict_no_change']}/{b['negatives']}" if b["negatives"] else "-"
        print(f"  {cat:<15} {_pct(b['passed'], b['cases']):<14} "
              f"{_pct(b['positives_passed'], b['positives']):<14} {neg:<16} {strict}")
    o = summary["overall"]
    print(f"\nOverall: {_pct(o['passed'], o['cases'])} | positives "
          f"{_pct(o['positives_passed'], o['positives'])} | negatives quiet "
          f"{_pct(o['negatives_quiet'], o['negatives'])} "
          f"(strict No Change {o['negatives_strict_no_change']}/{o['negatives']})")


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    ap.add_argument("--repo", default=str(DEFAULT_REPO),
                    help="checkout to import ctxwitch from (default: this one)")
    ap.add_argument("--cases", default="cases",
                    help="case module in this directory (default: cases; also: holdout_cases)")
    ap.add_argument("--category", action="append", help="only run these categories")
    ap.add_argument("--case", action="append", help="only run cases whose id starts with this")
    ap.add_argument("--failures", action="store_true", help="only print failing cases")
    ap.add_argument("--json", help="write per-case results + summary to this file")
    args = ap.parse_args(argv)

    repo = Path(args.repo).resolve()
    ctxwitch, diff_code = _import_ctxwitch(repo)
    cases_mod = _load_cases(args.cases)
    cases = cases_mod.CASES
    if args.category:
        cases = [c for c in cases if c["category"] in args.category]
    if args.case:
        cases = [c for c in cases if any(c["id"].startswith(p) for p in args.case)]

    results = [run_case(c, diff_code) for c in cases]
    summary = summarize(results, cases_mod.CATEGORIES)
    label = f"ctxwitch {getattr(ctxwitch, '__version__', '?')} from {repo}"
    print_table(results, summary, args.failures, label)

    if args.json:
        payload = {"ctxwitch_version": getattr(ctxwitch, "__version__", "?"),
                   "repo": str(repo), "summary": summary, "results": results}
        Path(args.json).write_text(json.dumps(payload, indent=2) + "\n", encoding="utf-8")
    return 0


if __name__ == "__main__":
    sys.exit(main())
