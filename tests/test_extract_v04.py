"""v0.4 extraction engine: raw-SDK coverage, prompt-file formats, nested
config, prompt-like constants and multi-surface diffs.

All sources are synthetic, written from each API's documentation.
"""

from __future__ import annotations

from ctxwitch.core.dimensions import Severity
from ctxwitch.extract import diff_code, extract_snapshot, extract_snapshots


# ── raw SDK calls ───────────────────────────────────────────────────────────


def test_openai_responses_instructions():
    src = '''
from openai import OpenAI
client = OpenAI()
r = client.responses.create(model="gpt-5", instructions="Never give tax advice.", input="q",
                            reasoning={"effort": "low"}, tools=[{"type": "web_search"}])
'''
    snap = extract_snapshot(src, source_file="a.py")
    assert snap.system_prompt == "Never give tax advice."
    assert snap.reasoning == {"effort": "low"}
    assert [t.name for t in snap.tools] == ["web_search"]


def test_chat_messages_developer_role_and_constant():
    src = '''
BASE = [{"role": "system", "content": "Only in-stock items."}]
def ask(q):
    return client.chat.completions.create(model="gpt-4o", messages=BASE + [{"role": "user", "content": q}],
                                          response_format={"type": "json_object"}, tool_choice="auto")
'''
    snap = extract_snapshot(src, source_file="a.py")
    assert snap.system_prompt == "Only in-stock items."
    assert snap.output_schema == {"type": "json_object"}
    assert snap.tool_choice == "auto"
    dev = ('r = client.chat.completions.create(model="gpt-4.1", messages=[{"role": "developer",'
           ' "content": "Never ask about age."}, {"role": "user", "content": q}])\n')
    assert extract_snapshot(dev).system_prompt == "Never ask about age."


def test_anthropic_system_content_blocks_and_thinking():
    src = '''
r = client.messages.create(model="claude-sonnet-4-5", max_tokens=1024,
    system=[{"type": "text", "text": "Never judge cases.", "cache_control": {"type": "ephemeral"}}],
    thinking={"type": "enabled", "budget_tokens": 4000}, messages=history)
'''
    snap = extract_snapshot(src)
    assert snap.system_prompt == "Never judge cases."
    assert snap.reasoning == {"thinking": "enabled", "budget_tokens": 4000}


# ── prompt files and config ─────────────────────────────────────────────────


def test_jinja_template_comment_is_ignored():
    old = "You are {{ name }}.\nNever promise refunds.\n"
    new = "{# owner: platform #}\nYou are {{name}}.\nNever promise refunds.\n"
    report, o, _ = diff_code(old, new, source_file="prompts/system.j2")
    assert o.system_prompt.startswith("You are {{ name }}.")
    assert report.compound_severity == Severity.NO_CHANGE


def test_dotprompt_frontmatter_is_config():
    src = "---\nmodel: googleai/gemini-2.5-pro\nconfig:\n  temperature: 0.2\n---\nYou are a chef.\n"
    snap = extract_snapshot(src, source_file="recipes.prompt")
    assert snap.model == "googleai/gemini-2.5-pro"
    assert snap.temperature == 0.2
    assert snap.system_prompt == "You are a chef."


def test_toml_prompt_file():
    src = '[assistant]\nmodel = "gpt-4.1"\n\n[assistant.prompts]\nsystem = """\nYou are IT support.\nNever reset passwords.\n"""\n'
    snap = extract_snapshot(src, source_file="config/helpdesk.toml")
    assert snap.model == "gpt-4.1"
    assert "Never reset passwords." in snap.system_prompt


def test_mini_toml_fallback_parser():
    from ctxwitch.extract.extractor import _mini_toml

    data = _mini_toml('top = 1\n[a.b]\nname = "x"\nflag = true\ntext = """\nline1\nline2"""\n')
    assert data == {"top": 1, "a": {"b": {"name": "x", "flag": True, "text": "line1\nline2"}}}


def test_nested_yaml_prompt_and_llm_block():
    src = ("agent:\n  llm:\n    model: gpt-4o\n    temperature: 0.1\n  prompts:\n"
           "    system: |\n      You are a claims assistant.\n      Never approve claims.\n")
    snap = extract_snapshot(src, source_file="config/agent.yaml")
    assert snap.model == "gpt-4o" and snap.temperature == 0.1
    assert snap.system_prompt.startswith("You are a claims assistant.")


def test_crewai_agents_yaml_is_rendered_like_crewai():
    src = "researcher:\n  role: Researcher\n  goal: Find papers.\n  backstory: Meticulous.\n"
    snap = extract_snapshot(src, source_file="config/agents.yaml")
    assert snap.system_prompt == "You are Researcher. Meticulous.\nYour personal goal is: Find papers."


def test_flat_config_keeps_v03_behavior():
    snap = extract_snapshot("model: gpt-4o\nsystem_prompt: Be nice.\nversion: 1.0\n", source_file="a.yaml")
    assert snap.model == "gpt-4o" and snap.system_prompt == "Be nice."


# ── prompt constants ────────────────────────────────────────────────────────


def test_instruction_shaped_constant_without_prompt_name_is_read():
    src = ('GUIDELINES = """\nYou are the Acme returns assistant.\nYou must refuse returns after '
           '30 days.\nNever offer store credit unless asked.\n"""\n')
    snap = extract_snapshot(src, source_file="rules.py")
    assert snap is not None and snap.source_framework == "python-prompt-module"


def test_sql_and_error_text_constants_are_not_prompts():
    sql = 'Q = """\nSELECT id FROM tickets WHERE status = \'open\' ORDER BY created_at DESC\n"""\n'
    err = ('ERROR_MESSAGE = "You must provide an API key. You should set OPENAI_API_KEY in your '
           'environment and then you can run the command again, it will always work."\n')
    assert extract_snapshots(sql, source_file="q.py") == []
    assert extract_snapshots(err, source_file="e.py") == []


def test_unconsumed_prompt_constant_next_to_an_agent_is_still_read():
    src = '''
from google.adk.agents import LlmAgent
SUMMARY_PROMPT = "Summarize the conversation in three bullets. Never include names."
agent = LlmAgent(name="S", instruction="Help customers with orders.")
'''
    kinds = sorted(s.source_framework for s in extract_snapshots(src, source_file="a.py"))
    assert kinds == ["adk", "python-prompt-module"]


def test_consumed_prompt_constant_is_not_double_counted():
    src = '''
from google.adk.agents import LlmAgent
SUPPORT_PROMPT = "You are a support agent. Escalate refunds above $100 to a human."
agent = LlmAgent(name="S", instruction=SUPPORT_PROMPT)
'''
    assert [s.source_framework for s in extract_snapshots(src, source_file="a.py")] == ["adk"]


# ── multi-surface diffs ─────────────────────────────────────────────────────


def test_change_in_second_agent_of_file_is_scored():
    src = '''
from google.adk.agents import LlmAgent
billing = LlmAgent(name="Billing", instruction="Billing only.")
triage = LlmAgent(name="Triage", instruction="{rule}", sub_agents=[billing])
'''
    report, old, _ = diff_code(src.format(rule="Never answer billing questions yourself."),
                               src.format(rule="You may answer billing questions yourself."),
                               source_file="a.py")
    assert old.name == "Billing"  # primary snapshot = first agent, as before
    assert report.compound_severity >= Severity.SIGNIFICANT


def test_variable_rename_pairs_by_agent_name():
    old = 'from google.adk.agents import LlmAgent\nroot = LlmAgent(name="S", instruction="Help.")\n'
    new = 'from google.adk.agents import LlmAgent\nsupport = LlmAgent(name="S", instruction="Help.")\n'
    report, _, _ = diff_code(old, new, source_file="a.py")
    assert report.compound_severity == Severity.NO_CHANGE


def test_agent_added_to_multi_agent_file_is_minor_presence_change():
    old = 'from google.adk.agents import LlmAgent\na = LlmAgent(name="A", instruction="Help.")\n'
    new = old + 'b = LlmAgent(name="B", instruction="Close accounts.")\n'
    report, _, _ = diff_code(old, new, source_file="a.py")
    assert report.compound_severity == Severity.MINOR
    assert any("Agent 'B' added" in i.reason for i in report.changed_dimensions)


def test_toml_manifests_are_out_of_scope_but_agent_toml_is_in():
    from ctxwitch.extract.scope import AGENT, EXCLUDED, classify_path

    for path in ("pyproject.toml", "Cargo.toml", ".ruff.toml", "tools/uv.toml"):
        assert classify_path(path).surface == EXCLUDED, path
    for path in ("config/helpdesk.toml", "agent/prompts.toml", "prompts/system.j2",
                 "prompts/recipes.prompt"):
        assert classify_path(path).surface == AGENT, path


def test_star_kwargs_from_a_dict_constant_are_read():
    src = 'PARAMS = {{"model": "gpt-4o", "temperature": {t}}}\nr = client.chat.completions.create(**PARAMS, messages=m)\n'
    snap = extract_snapshot(src.format(t=0.1))
    assert snap.model == "gpt-4o" and snap.temperature == 0.1
    report, _, _ = diff_code(src.format(t=0.1), src.format(t=0.9))
    assert report.compound_severity >= Severity.SIGNIFICANT


def test_opaque_star_kwargs_change_is_unreadable_untouched_is_not():
    src = 'def ask(m, cfg):\n    return client.chat.completions.create(model="gpt-4o", messages=m, **{v})\n'
    report, _, _ = diff_code(src.format(v="cfg"), src.format(v="cfg.overrides"))
    assert report.unreadable_fields == ["kwargs"]
    report, _, _ = diff_code(src.format(v="cfg"), "# c\n" + src.format(v="cfg"))
    assert not report.unreadable
