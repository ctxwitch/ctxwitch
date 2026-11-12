"""`witch ci`: couldn't-read entries are listed, never scored or blocking."""

from __future__ import annotations

import subprocess

import pytest

from ctxwitch.ci import run_ci
from ctxwitch.core.dimensions import Severity


def _git(cwd, *args):
    subprocess.run(["git", *args], cwd=cwd, capture_output=True, check=True)


@pytest.fixture
def repo(tmp_path):
    _git(tmp_path, "init")
    _git(tmp_path, "config", "user.email", "t@t.co")
    _git(tmp_path, "config", "user.name", "t")
    return tmp_path


def _commit(repo, msg):
    _git(repo, "add", "-A")
    _git(repo, "commit", "-m", msg)
    return subprocess.run(["git", "rev-parse", "HEAD"], cwd=repo,
                          capture_output=True, text=True).stdout.strip()


AGENT = '''from google.adk.agents import LlmAgent
from support.prompts import load_prompt

root_agent = LlmAgent(name="support", model="gemini-2.5-flash", instruction=load_prompt("{v}"))
'''


def test_ci_lists_unreadable_change_without_blocking(repo):
    (repo / "agent.py").write_text(AGENT.format(v="v1"))
    base = _commit(repo, "baseline")
    (repo / "agent.py").write_text(AGENT.format(v="v2"))
    _commit(repo, "pr")

    report = run_ci(base=base, repo_root=repo, fail_on="minor")
    assert report.changes == []
    assert report.compound_severity == Severity.NO_CHANGE
    assert not report.blocked
    assert report.files_scanned == 1
    assert [u.field for u in report.unreadable] == ["system_prompt"]

    md = report.to_markdown()
    assert "Couldn't read" in md and "`agent.py`" in md
    d = report.to_dict()
    assert d["unreadable"][0]["field"] == "system_prompt"
    assert d["unreadable"][0]["file"] == "agent.py"


def test_ci_untouched_dynamic_value_is_not_listed(repo):
    (repo / "agent.py").write_text(AGENT.format(v="v1"))
    base = _commit(repo, "baseline")
    (repo / "agent.py").write_text("# note\n" + AGENT.format(v="v1"))
    _commit(repo, "pr")

    report = run_ci(base=base, repo_root=repo)
    assert report.unreadable == []
    assert "Couldn't read" not in report.to_markdown()
