"""Framework dispatch + extraction for non-ADK agent frameworks, other agent
APIs and prompt-file formats (v0.4 coverage).

All sources are synthetic, written from each framework's documented API.
"""

from __future__ import annotations

from ctxwitch.core.dimensions import Dimension, Severity
from ctxwitch.extract import diff_code, extract_snapshot, extract_snapshots


def _changed(report):
    return {i.dimension for i in report.changed_dimensions}


# ── dispatch ────────────────────────────────────────────────────────────────


def test_openai_agents_agent_is_not_claimed_by_adk():
    src = 'from agents import Agent\na = Agent(name="S", instructions="Never refund.")\n'
    snap = extract_snapshot(src, source_file="a.py")
    assert snap.source_framework == "openai-agents"
    assert snap.system_prompt == "Never refund."


def test_unimported_agent_dispatch_uses_kwargs():
    assert extract_snapshot('a = Agent(role="R", goal="G", backstory="B")\n').source_framework == "crewai"
    assert extract_snapshot('a = Agent(name="x", instruction="Hi there.")\n').source_framework == "adk"
    assert extract_snapshot('a = LlmAgent(name="x", model="m")\n').source_framework == "adk"


def test_agent_from_unknown_module_is_not_guessed():
    src = 'from myapp.core import Agent\na = Agent(name="x", instructions="Hello there.")\n'
    assert extract_snapshots(src, source_file="a.py") == []


def test_framework_filter_still_selects_one_adapter():
    src = 'from agents import Agent\na = Agent(name="S", instructions="Hi.")\n'
    assert extract_snapshots(src, framework="adk") == []
    assert len(extract_snapshots(src, framework="openai-agents")) == 1


# ── frameworks ──────────────────────────────────────────────────────────────


def test_openai_agents_full_surface():
    src = '''
from agents import Agent, ModelSettings, function_tool, handoff
from agents.mcp import MCPServerStdio
from pydantic import BaseModel

class Out(BaseModel):
    category: str

@function_tool
def lookup(order_id: str) -> str:
    """Look up an order."""
    return ""

fs = MCPServerStdio(params={"command": "npx", "args": ["-y", "server-fs", "/data"]})
billing = Agent(name="Billing", instructions="Billing only.")
triage = Agent(
    name="Triage",
    instructions="Route requests.",
    model="gpt-4.1",
    model_settings=ModelSettings(temperature=0.3, tool_choice="required"),
    tools=[lookup],
    handoffs=[billing, handoff(billing)],
    mcp_servers=[fs],
    output_type=Out,
)
'''
    snaps = {s.name: s for s in extract_snapshots(src, source_file="a.py")}
    t = snaps["Triage"]
    assert t.model == "gpt-4.1" and t.temperature == 0.3
    assert t.tool_choice == "required"
    assert [x.name for x in t.tools] == ["lookup"]
    assert t.tools[0].description == "Look up an order."
    assert t.tools[0].parameters == {"order_id": "str"}
    assert t.handoffs == ["Billing", "Billing"]
    assert t.mcp_servers[0]["target"].startswith("npx -y server-fs")
    assert t.output_schema == {"type": "class", "name": "Out", "fields": {"category": "str"}}
    assert "tool:lookup" in t.code_fingerprints


def test_pydantic_ai_prompt_parts_and_decorators():
    src = '''
from pydantic_ai import Agent, RunContext
agent = Agent("openai:gpt-4o", system_prompt="Base rules.", instructions=["Be brief."])

@agent.system_prompt
def extra(ctx: RunContext[str]) -> str:
    return "Never book without confirmation."

@agent.tool_plain(requires_approval=True)
def cancel(booking_id: str) -> str:
    """Cancel a booking."""
    return ""
'''
    snap = extract_snapshot(src, source_file="a.py")
    assert snap.source_framework == "pydantic-ai"
    assert snap.model == "openai:gpt-4o"
    assert snap.system_prompt == "Base rules.\n\nBe brief.\n\nNever book without confirmation."
    assert snap.tools[0].name == "cancel" and snap.tools[0].requires_confirmation


def test_crewai_agent_task_crew():
    src = '''
from crewai import Agent, Crew, Process, Task
a = Agent(role="Analyst", goal="Summarize news.", backstory="Careful.", llm="gpt-4o",
          allow_delegation=False, max_iter=10, verbose=True)
t = Task(description="Summarize.", expected_output="Five bullets.", agent=a, human_input=True)
c = Crew(agents=[a], tasks=[t], process=Process.hierarchical)
'''
    snaps = {s.kind: s for s in extract_snapshots(src, source_file="a.py")}
    assert snaps["agent"].system_prompt == "You are Analyst. Careful.\nYour personal goal is: Summarize news."
    assert snaps["agent"].autonomy == {"allow_delegation": False}
    assert snaps["agent"].limits == {"max_iter": 10}
    assert "The output must be: Five bullets." in snaps["task"].system_prompt
    assert snaps["task"].hitl == {"human_input": True}
    assert snaps["crew"].autonomy["process"] == "hierarchical"


def test_crewai_verbose_flag_is_not_behavior():
    src = 'from crewai import Agent\na = Agent(role="R", goal="G.", backstory="B.", verbose={v})\n'
    report, _, _ = diff_code(src.format(v="True"), src.format(v="False"), source_file="a.py")
    assert report.compound_severity == Severity.NO_CHANGE


def test_agno_instructions_and_model_object():
    src = '''
from agno.agent import Agent
from agno.models.openai import OpenAIChat
agent = Agent(model=OpenAIChat(id="gpt-4o", temperature=0.2), description="HR helper.",
              instructions=["Only HR.", "No salaries."], tool_call_limit=3, markdown=True)
'''
    snaps = extract_snapshots(src, source_file="a.py")
    assert len(snaps) == 1  # the OpenAIChat(...) object is folded into the agent
    snap = snaps[0]
    assert snap.model == "gpt-4o" and snap.temperature == 0.2
    assert snap.system_prompt == "HR helper.\n\n- Only HR.\n- No salaries."
    assert snap.limits == {"tool_call_limit": 3}


def test_autogen_agentchat_and_classic():
    src = '''
from autogen_agentchat.agents import AssistantAgent
from autogen_ext.models.openai import OpenAIChatCompletionClient
client = OpenAIChatCompletionClient(model="gpt-4o", temperature=0)
a = AssistantAgent(name="coder", model_client=client, system_message="Write code.")
'''
    snaps = extract_snapshots(src, source_file="a.py")
    assert [s.kind for s in snaps] == ["agent"]
    assert snaps[0].model == "gpt-4o" and snaps[0].temperature == 0.0
    assert snaps[0].system_prompt == "Write code."
    classic = '''
from autogen import UserProxyAgent
u = UserProxyAgent("user", human_input_mode="NEVER", code_execution_config={"work_dir": "w", "use_docker": False})
'''
    snap = extract_snapshot(classic, source_file="a.py")
    assert snap.hitl == {"human_input_mode": "NEVER"}
    assert snap.autonomy == {"code_execution": "local"}


def test_langgraph_react_agent_with_model_object():
    src = '''
from langchain_openai import ChatOpenAI
from langgraph.prebuilt import create_react_agent
SYSTEM = "You are a SQL analyst. Never run DELETE."
llm = ChatOpenAI(model="gpt-4o", temperature=0)
agent = create_react_agent(llm, tools=[run_query], state_modifier=SYSTEM,
                           interrupt_before=["tools"])
'''
    snaps = extract_snapshots(src, source_file="a.py")
    assert len(snaps) == 1
    snap = snaps[0]
    assert snap.model == "gpt-4o" and snap.temperature == 0.0
    assert snap.system_prompt == "You are a SQL analyst. Never run DELETE."
    assert snap.hitl == {"interrupt_before": ["tools"]}


def test_langchain_prompt_template_and_system_message():
    src = '''
from langchain_core.prompts import ChatPromptTemplate, MessagesPlaceholder
from langchain_core.messages import SystemMessage
p = ChatPromptTemplate.from_messages([("system", "Be formal."), MessagesPlaceholder("h"), ("human", "{q}")])
def build(q):
    return [SystemMessage(content="Never diagnose."), q]
'''
    prompts = sorted(s.system_prompt for s in extract_snapshots(src, source_file="a.py"))
    assert prompts == ["Be formal.", "Never diagnose."]


def test_standalone_chat_model_diff():
    old = 'from langchain_openai import ChatOpenAI\nllm = ChatOpenAI(model="gpt-4o", temperature=0)\n'
    report, o, n = diff_code(old, old.replace('"gpt-4o"', '"gpt-4o-mini"'), source_file="llm.py")
    assert o.kind == "model"
    assert Dimension.TASK_SCOPE in _changed(report)


def test_claude_agent_sdk_options():
    src = '''
from claude_agent_sdk import ClaudeAgentOptions
o = ClaudeAgentOptions(system_prompt="Maintain the repo.", allowed_tools=["Read", "Edit"],
                       permission_mode="acceptEdits", max_turns=5,
                       mcp_servers={"gh": {"command": "npx", "args": ["gh-mcp"]}})
'''
    snap = extract_snapshot(src, source_file="a.py")
    assert snap.system_prompt == "Maintain the repo."
    assert [t.name for t in snap.tools] == ["Read", "Edit"]
    assert snap.hitl == {"permission_mode": "acceptEdits"}
    assert snap.limits == {"max_turns": 5}
    assert snap.mcp_servers == [{"target": "npx gh-mcp", "name": "gh"}]


# ── agent logic registered through framework APIs (code-change honesty) ─────


def test_langgraph_router_body_change_is_unreadable():
    src = '''
from langgraph.graph import START, StateGraph
def route(state):
    return "human" if state["risk"] > {t} else "auto"
b = StateGraph(dict)
b.add_node("review", review)
b.add_conditional_edges("review", route, ["human", "auto"])
graph = b.compile()
'''
    report, _, _ = diff_code(src.format(t=0.7), src.format(t=0.95), source_file="g.py")
    assert report.compound_severity == Severity.NO_CHANGE
    assert report.unreadable_fields == ["router:review:route"]
    assert Dimension.AUTONOMY in report.unreadable_dimensions


def test_langgraph_graph_structure_is_read():
    src = '''
from langgraph.graph import END, START, StateGraph
from langgraph.types import interrupt
def approve(state):
    return interrupt("ok?")
b = StateGraph(dict)
b.add_node("draft", draft)
b.add_node("approve", approve)
b.add_edge(START, "draft")
b.add_edge("draft", "approve")
graph = b.compile(interrupt_after=["draft"])
'''
    snap = extract_snapshot(src, source_file="g.py")
    assert snap.kind == "graph"
    assert snap.workflow["nodes"] == ["approve", "draft"]
    assert "draft->approve" in snap.workflow["edges"]
    assert snap.hitl == {"interrupt_after": ["draft"], "interrupt_calls": ["approve"]}


def test_openai_agents_guardrail_body_change_is_unreadable_safety():
    src = '''
from agents import Agent, input_guardrail
@input_guardrail
async def block_pii(ctx, agent, text):
    return {body}
agent = Agent(name="S", instructions="Help.", input_guardrails=[block_pii])
'''
    report, _, _ = diff_code(src.format(body="check(text)"), src.format(body="None"), source_file="a.py")
    assert report.unreadable_fields == ["guardrail:block_pii"]
    assert report.unreadable_dimensions == [Dimension.SAFETY]


def test_pydantic_ai_decorated_tool_body_change_is_unreadable():
    src = '''
from pydantic_ai import Agent
agent = Agent("openai:gpt-4o", instructions="Calendar help.")
@agent.tool_plain
def cancel(meeting_id: str) -> str:
    """Cancel a meeting."""
    return {body}
'''
    report, _, _ = diff_code(src.format(body="cal.tentative(meeting_id)"),
                             src.format(body="cal.delete(meeting_id)"), source_file="a.py")
    assert report.unreadable_fields == ["tool:cancel"]


def test_tool_parameter_rename_is_a_readable_minor_change():
    src = '''
from agents import Agent, function_tool
@function_tool
def lookup({p}: str) -> str:
    """Look up an order."""
    return orders.get({p})
agent = Agent(name="S", instructions="Help.", tools=[lookup])
'''
    report, _, _ = diff_code(src.format(p="order_id"), src.format(p="order_number"), source_file="a.py")
    assert not report.unreadable  # same body modulo names: no code change
    assert report.compound_severity == Severity.MINOR  # the schema the model sees changed


def test_generic_subscript_constructor_is_recognized():
    src = 'from agents import Agent\nagent = Agent[UserCtx](name="S", instructions="Never refund.")\n'
    snap = extract_snapshot(src, source_file="a.py")
    assert snap.source_framework == "openai-agents"
    assert snap.system_prompt == "Never refund."
