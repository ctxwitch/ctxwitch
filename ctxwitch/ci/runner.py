"""Run CBIA across every changed file in a PR and aggregate one report.

Given a base git ref and a head (default: working tree / HEAD), this:
  1. lists the files changed between them and keeps only those on an analyzed
     surface (see ctxwitch.extract.scope) — eval prompts, vendored code,
     generated data etc. are listed as skipped, not scored,
  2. reports byte-identical delete + add pairs as moves, not as changes,
  3. for each witch.yaml-style context file, diffs it via CBIA,
  4. for every other agent file — code (.py), prompt files (.md/.txt …) and
     config (.yaml/.json) — extracts the behavioral surface at both revisions
     and diffs *that* via CBIA, routed by the extractor's own file kind so
     `witch ci` and `witch scan --diff` score the same files the same way,
  5. aggregates all per-dimension impacts, attributes them to files, and
     computes an overall compound severity + a pass/block verdict.

No network, no telemetry — pure local git + the deterministic CBIA pipeline.
"""

from __future__ import annotations

import subprocess
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence, Tuple

import yaml

from ctxwitch.core.behavioral import analyze_behavioral_impact
from ctxwitch.core.dimensions import Severity
from ctxwitch.extract.extractor import _file_kind
from ctxwitch.extract.scope import (
    AGENT,
    CODING_ASSISTANT,
    EXCLUDED,
    classify_path,
    detect_moves,
    is_analyzed,
)

# severity → the resource the change should be routed to (advisory text only;
# the free Action does not trigger these — it recommends them).
_ADVISORY = {
    Severity.BREAKING: "requires human / security review",
    Severity.SIGNIFICANT: "run evaluation suite / agent replay",
    Severity.MINOR: "review recommended",
    Severity.COSMETIC: "no additional testing",
}

_EMOJI = {
    Severity.BREAKING: "🔴",
    Severity.SIGNIFICANT: "🟠",
    Severity.MINOR: "🟡",
    Severity.COSMETIC: "🟢",
    Severity.NO_CHANGE: "⚪",
}

_FAIL_ON = {
    "breaking": Severity.BREAKING,
    "significant": Severity.SIGNIFICANT,
    "minor": Severity.MINOR,
    "never": None,
}


@dataclass
class CIChange:
    """One behavioral change attributed to a file."""

    file: str
    dimension: str
    severity: Severity
    reason: str
    surface: str = AGENT

    @property
    def advisory(self) -> str:
        return _ADVISORY.get(self.severity, "review recommended")

    @property
    def emoji(self) -> str:
        return _EMOJI.get(self.severity, "⚪")


@dataclass
class CIMove:
    """A file moved with byte-identical content — no behavioral change."""

    old_file: str
    new_file: str


@dataclass
class CISkip:
    """A changed file left out because it isn't an analyzed agent surface."""

    file: str
    reason: str
    surface: str = EXCLUDED


@dataclass
class CIUnreadable:
    """A changed behavior-bearing field the analyzer could not read.

    Listed for review; never part of the severity or the block verdict.
    """

    file: str
    field: str
    reason: str
    dimensions: List[str] = field(default_factory=list)
    kind: str = "dynamic_value"
    surface: str = AGENT


@dataclass
class CIReport:
    changes: List[CIChange] = field(default_factory=list)
    files_scanned: int = 0
    moves: List[CIMove] = field(default_factory=list)
    skipped: List[CISkip] = field(default_factory=list)
    unreadable: List[CIUnreadable] = field(default_factory=list)
    compound_severity: Severity = Severity.NO_CHANGE
    fail_on: Optional[Severity] = Severity.BREAKING

    @property
    def blocked(self) -> bool:
        if self.fail_on is None:
            return False
        return self.compound_severity >= self.fail_on

    def to_markdown(self, version: str = "") -> str:
        title = "## 🧙 ctxwitch — Agent Behavioral Scan\n"
        if not self.changes:
            body = (
                "No behavioral changes detected in this PR's agent config or code.\n"
                if not self.unreadable else
                "No *readable* behavioral changes detected — but some changed fields "
                "could not be analyzed (see below).\n"
            )
            return (title + "\n" + body + self._unreadable_notes() + self._scope_notes()
                    + _footer(version))

        # order most-severe first
        rows = sorted(self.changes, key=lambda c: -int(c.severity))
        n = len(rows)
        header = (
            f"\n**{n} behavioral change{'s' if n != 1 else ''} detected** "
            f"across {self.files_scanned} scanned file"
            f"{'s' if self.files_scanned != 1 else ''}.\n\n"
        )
        table = (
            "| Severity | Change | Dimension | Recommended |\n"
            "|---|---|---|---|\n"
        )
        for c in rows:
            reason = c.reason.replace("|", "\\|").strip()
            if len(reason) > 80:
                reason = reason[:77] + "…"
            if c.surface != AGENT:
                reason = f"[{c.surface}] {reason}"
            table += (
                f"| {c.emoji} {c.severity.label} | {reason} | "
                f"{c.dimension} | {c.advisory} |\n"
            )

        verdict = (
            f"\n**Policy result:** ❌ merge blocked "
            f"({self.compound_severity.label} change)\n"
            if self.blocked
            else "\n**Policy result:** ✅ passed\n"
        )
        return (title + header + table + verdict + self._unreadable_notes()
                + self._scope_notes() + _footer(version))

    def _unreadable_notes(self) -> str:
        if not self.unreadable:
            return ""
        out = ("\n**❓ Couldn't read** — changed, but not statically analyzable; "
               "not part of the severity or the policy result. Review by hand:\n\n"
               "| File | Field | May affect | Why |\n|---|---|---|---|\n")
        for u in self.unreadable:
            reason = u.reason.replace("|", "\\|").strip()
            if len(reason) > 120:
                reason = reason[:117] + "…"
            dims = ", ".join(u.dimensions) or "any prompt-driven dimension"
            out += f"| `{u.file}` | {u.field} | {dims} | {reason} |\n"
        return out

    def _scope_notes(self) -> str:
        out = ""
        if self.moves:
            out += "\n**Moved without content change** (not scored):\n"
            for m in self.moves:
                out += f"- `{m.old_file}` → `{m.new_file}`\n"
        if self.skipped:
            n = len(self.skipped)
            out += (
                f"\n<details><summary>{n} changed file{'s' if n != 1 else ''} "
                "not analyzed (not the product agent's behavioral surface)"
                "</summary>\n\n"
            )
            for s in self.skipped:
                out += f"- `{s.file}` — {s.reason}\n"
            if any(s.surface == CODING_ASSISTANT for s in self.skipped):
                out += (
                    "\nCoding-assistant instructions (CLAUDE.md, AGENTS.md, "
                    ".claude/ …) are analyzed with `--include-coding-assistant`.\n"
                )
            out += "\n</details>\n"
        return out

    def to_dict(self) -> Dict[str, Any]:
        return {
            "files_scanned": self.files_scanned,
            "compound_severity": self.compound_severity.label,
            "blocked": self.blocked,
            "changes": [
                {
                    "file": c.file,
                    "surface": c.surface,
                    "dimension": c.dimension,
                    "severity": c.severity.label,
                    "reason": c.reason,
                    "advisory": c.advisory,
                }
                for c in self.changes
            ],
            "unreadable": [
                {
                    "file": u.file,
                    "surface": u.surface,
                    "field": u.field,
                    "kind": u.kind,
                    "dimensions": list(u.dimensions),
                    "reason": u.reason,
                }
                for u in self.unreadable
            ],
            "moves": [{"from": m.old_file, "to": m.new_file} for m in self.moves],
            "skipped": [{"file": s.file, "reason": s.reason} for s in self.skipped],
        }


def _footer(version: str) -> str:
    v = f" v{version}" if version else ""
    return (
        "\n<sub>🔒 Ran locally in your CI — no prompts, code, or data left your "
        f"infrastructure. ctxwitch{v}</sub>\n"
    )


# ── the runner ──────────────────────────────────────────────────────────────


def run_ci(
    base: str,
    head: Optional[str] = None,
    repo_root: Optional[Path] = None,
    framework: Optional[str] = None,
    fail_on: str = "breaking",
    include_coding_assistant: bool = False,
    include_paths: Sequence[str] = (),
) -> CIReport:
    """Aggregate CBIA across the files changed between `base` and `head`.

    Only the product agent's surface is analyzed by default. Coding-assistant
    instructions (CLAUDE.md, AGENTS.md, .claude/ …) are opt-in via
    `include_coding_assistant`; `include_paths` globs force any path in.
    """
    root = Path(repo_root or Path.cwd())
    report = CIReport(fail_on=_FAIL_ON.get(fail_on, Severity.BREAKING))
    surfaces = {AGENT, CODING_ASSISTANT} if include_coding_assistant else {AGENT}

    sources: Dict[str, Tuple[str, str]] = {}
    for path in _changed_files(base, head, root):
        if not is_analyzed(path, surfaces, include_paths):
            scope = classify_path(path)
            report.skipped.append(CISkip(path, scope.label, scope.surface))
            continue
        old_src = _git_show(base, path, root)
        new_src = _git_show(head, path, root) if head else _read_worktree(root / path)
        sources[path] = (old_src, new_src)

    for old_path, new_path in detect_moves(sources):
        src = sources[new_path][1]
        if _has_surface(new_path, src, framework):
            report.moves.append(CIMove(old_path, new_path))
        del sources[old_path], sources[new_path]

    for path, (old_src, new_src) in sources.items():
        impacts, unresolved = _analyze_file(path, old_src, new_src, framework)
        surface = classify_path(path).surface
        for dim, sev, reason in impacts:
            if sev > Severity.NO_CHANGE:
                report.changes.append(CIChange(str(path), dim, sev, reason, surface))
        for u in unresolved:
            report.unreadable.append(CIUnreadable(
                file=str(path),
                field=(f"[{u.agent}] " if u.agent else "") + u.field,
                reason=u.reason,
                dimensions=[d.display_name for d in u.dimensions],
                kind=u.kind,
                surface=surface,
            ))
        if impacts or unresolved:
            report.files_scanned += 1

    if report.changes:
        report.compound_severity = max(c.severity for c in report.changes)
    return report


def _ci_kind(path) -> Optional[str]:
    """The extractor's file kind for a changed path, or None if CI skips it.

    The extractor treats extensionless names as Python (back-compat for string
    callers); in a repo those are Makefiles and Dockerfiles, so skip them.
    """
    kind = _file_kind(str(path))
    if kind == "other" or (kind == "python" and not str(path).lower().endswith(".py")):
        return None
    return kind


def _analyze_file(path, old_src, new_src, framework):
    """Return ([(dimension, severity, reason)], [UnresolvedChange]) for one file."""
    kind = _ci_kind(path)
    if kind is None:
        return [], []
    try:
        if kind == "config" and _is_yaml(path):
            old, new = _load_yaml(old_src), _load_yaml(new_src)
            # A witch.yaml context keeps its native CBIA path.
            if _is_context(old) or _is_context(new):
                return _impacts(analyze_behavioral_impact(old or {}, new or {})), []
        return _analyze_code(path, old_src, new_src, framework)
    except Exception:
        # A single malformed file must never fail the whole CI run.
        return [], []


def _has_surface(path, src, framework) -> bool:
    """Would this file be analyzed as an agent surface at all?"""
    kind = _ci_kind(path)
    if kind is None:
        return False
    try:
        if kind == "config" and _is_yaml(path) and _is_context(_load_yaml(src)):
            return True
        from ctxwitch.extract.extractor import extract_snapshots

        snaps = extract_snapshots(src, source_file=str(path), framework=framework)
        if kind == "python":
            return bool(snaps)
        # The prompt/config readers return a snapshot for any text / any dict;
        # only count one that actually carries behavioral fields.
        return any(_carries_behavior(s) for s in snaps)
    except Exception:
        return False


def _carries_behavior(snap) -> bool:
    return bool(
        snap.system_prompt.strip() or snap.model or snap.temperature is not None
        or snap.max_tokens is not None or snap.tools or snap.blocked_topics
        or snap.guardrails or snap.rag_config or snap.memory or snap.sampling
        or snap.handoffs or snap.mcp_servers or snap.hitl or snap.limits
        or snap.tool_choice or snap.output_schema or snap.reasoning or snap.autonomy
    )


def _is_yaml(path) -> bool:
    return str(path).lower().endswith((".yaml", ".yml"))


def _load_yaml(src):
    return yaml.safe_load(src) if src else {}


def _analyze_code(path, old_src, new_src, framework):
    from ctxwitch.extract.extractor import diff_code

    if not old_src and not new_src:
        return [], []
    report, old_snap, new_snap = diff_code(
        old_src or "", new_src or "", source_file=str(path), framework=framework
    )
    if old_snap is None and new_snap is None:
        return [], []  # no agent in this file
    return _impacts(report), list(getattr(report, "unresolved", []) or [])


def _impacts(report):
    return [
        (i.dimension.display_name, i.severity, i.reason or "")
        for i in report.impacts
        if i.severity > Severity.NO_CHANGE
    ]


def _is_context(data) -> bool:
    return (
        isinstance(data, dict)
        and isinstance(data.get("components"), dict)
        and ("system_prompt" in data["components"] or "model" in data["components"])
    )


# ── git helpers ─────────────────────────────────────────────────────────────


def _changed_files(base: str, head: Optional[str], root: Path) -> List[str]:
    # --no-renames: a rename then lists both the deleted and the added path, so
    # detect_moves can tell a pure move from a move-plus-edit. With rename
    # detection on (git's default), --name-only lists only the new path and
    # the move reads as a brand-new file.
    args = ["git", "diff", "--name-only", "--no-renames", base]
    if head:
        args.append(head)
    try:
        out = subprocess.run(
            args, cwd=root, capture_output=True, text=True, check=True
        ).stdout
    except Exception:
        return []
    files = []
    for line in out.splitlines():
        line = line.strip()
        if line and _ci_kind(line):
            files.append(line)
    return files


def _git_show(ref: str, path: str, root: Path) -> str:
    try:
        return subprocess.run(
            ["git", "show", f"{ref}:{path}"],
            cwd=root, capture_output=True, text=True, check=True,
        ).stdout
    except Exception:
        return ""  # file didn't exist at that ref (added/removed)


def _read_worktree(path: Path) -> str:
    try:
        return path.read_text(encoding="utf-8")
    except Exception:
        return ""
