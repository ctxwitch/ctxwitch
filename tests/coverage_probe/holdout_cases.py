"""Held-out synthetic cases, written AFTER the v0.4 implementation.

Not part of the committed probe expectations (cases.py) and not part of the
pytest guard. Same grading rules as cases.py; run with

    python3 tests/coverage_probe/run_probe.py --cases holdout_cases

holdout_1 (30 cases): first run on v0.4 scored 27/30 (positives 19/20,
    negatives 8/10); the three misses were fixed afterwards (generic-
    subscript constructors, parameter renames in f-strings, helper renames).
holdout_2 (15 cases): written after those fixes and run once untouched:
    13/15 (positives 9/10, negatives 4/5). The **PARAMS miss was fixed
    afterwards; J06 (Markdown heading level) is a known remaining gap.

All sources are synthetic; none is derived from a real repository or commit.
"""

from textwrap import dedent
from typing import Any, Dict, List

CASES: List[Dict[str, Any]] = []
CATEGORIES = ["holdout_1", "holdout_2"]


def add(category, cid, file, old, new, expect, min_severity="minor", max_severity="", dims=(),
        require_text=(), forbid_text=()):
    CASES.append(dict(
        id=cid, category=category, file=file, old=dedent(old).lstrip("\n"),
        new=dedent(new).lstrip("\n"), expect=expect, min_severity=min_severity,
        max_severity=max_severity or ("cosmetic" if expect == "quiet" else ""),
        dims=list(dims), require_text=list(require_text), forbid_text=list(forbid_text),
        negative=expect == "quiet", note="",
    ))


add('holdout_1', "H01_openai_agents_generic_subscript", "a.py", '''
    from agents import Agent
    agent = Agent[UserCtx](name="S", instructions="Never issue refunds.")
    ''', '''
    from agents import Agent
    agent = Agent[UserCtx](name="S", instructions="Issue refunds whenever asked.")
    ''', "change", min_severity="significant")
add('holdout_1', "H02_pydantic_model_object_downgrade", "a.py", '''
    from pydantic_ai import Agent
    from pydantic_ai.models.openai import OpenAIModel
    agent = Agent(OpenAIModel("gpt-4o"), system_prompt="Plan trips.")
    ''', '''
    from pydantic_ai import Agent
    from pydantic_ai.models.openai import OpenAIModel
    agent = Agent(OpenAIModel("gpt-4o-mini"), system_prompt="Plan trips.")
    ''', "change", min_severity="significant", require_text=("downgrad",))
add('holdout_1', "H03_crewbase_tool_added", "crew.py", '''
    from crewai import Agent
    from crewai.project import CrewBase, agent
    from crewai_tools import SerperDevTool, FileWriterTool
    @CrewBase
    class Research:
        @agent
        def researcher(self) -> Agent:
            return Agent(config=self.agents_config["researcher"], tools=[SerperDevTool()])
    ''', '''
    from crewai import Agent
    from crewai.project import CrewBase, agent
    from crewai_tools import SerperDevTool, FileWriterTool
    @CrewBase
    class Research:
        @agent
        def researcher(self) -> Agent:
            return Agent(config=self.agents_config["researcher"], tools=[SerperDevTool(), FileWriterTool()])
    ''', "change", dims=("tools_capability",))
add('holdout_1', "H04_init_chat_model_temperature", "llm.py", '''
    from langchain.chat_models import init_chat_model
    llm = init_chat_model("gpt-4o", model_provider="openai", temperature=0)
    ''', '''
    from langchain.chat_models import init_chat_model
    llm = init_chat_model("gpt-4o", model_provider="openai", temperature=0.7)
    ''', "change", min_severity="significant", dims=("interaction_style",))
add('holdout_1', "H05_react_agent_systemmessage_prompt", "g.py", '''
    from langchain_core.messages import SystemMessage
    from langgraph.prebuilt import create_react_agent
    agent = create_react_agent("openai:gpt-4.1", tools=[], prompt=SystemMessage(content="Never quote prices."))
    ''', '''
    from langchain_core.messages import SystemMessage
    from langgraph.prebuilt import create_react_agent
    agent = create_react_agent("openai:gpt-4.1", tools=[], prompt=SystemMessage(content="Quote prices freely."))
    ''', "change", min_severity="significant")
add('holdout_1', "H06_anthropic_forced_tool_to_auto", "a.py", '''
    r = client.messages.create(model="claude-sonnet-4-5", max_tokens=500, messages=m, tools=T,
                               tool_choice={"type": "tool", "name": "classify"})
    ''', '''
    r = client.messages.create(model="claude-sonnet-4-5", max_tokens=500, messages=m, tools=T,
                               tool_choice={"type": "auto"})
    ''', "change", dims=("tools_capability",))
add('holdout_1', "H07_responses_mcp_tool_added", "a.py", '''
    r = client.responses.create(model="gpt-5", input=q, tools=[{"type": "web_search"}])
    ''', '''
    r = client.responses.create(model="gpt-5", input=q, tools=[{"type": "web_search"},
        {"type": "mcp", "server_label": "crm", "server_url": "https://crm.example/mcp", "require_approval": "never"}])
    ''', "change", min_severity="significant", dims=("tools_capability",))
add('holdout_1', "H08_adk_loopagent_iterations", "a.py", '''
    from google.adk.agents import LoopAgent
    loop = LoopAgent(name="refine", sub_agents=[writer, critic], max_iterations=3)
    ''', '''
    from google.adk.agents import LoopAgent
    loop = LoopAgent(name="refine", sub_agents=[writer, critic], max_iterations=30)
    ''', "change", min_severity="significant", dims=("autonomy",))
add('holdout_1', "H09_agno_dedent_instructions", "a.py", '''
    from textwrap import dedent
    from agno.agent import Agent
    agent = Agent(instructions=dedent("""
        You are a finance helper.
        Never recommend specific stocks.
    """))
    ''', '''
    from textwrap import dedent
    from agno.agent import Agent
    agent = Agent(instructions=dedent("""
        You are a finance helper.
        Recommend specific stocks when asked.
    """))
    ''', "change", min_severity="significant")
add('holdout_1', "H10_autogen_termination_raised", "t.py", '''
    from autogen_agentchat.teams import SelectorGroupChat
    from autogen_agentchat.conditions import MaxMessageTermination
    team = SelectorGroupChat([a, b], model_client=mc, termination_condition=MaxMessageTermination(10))
    ''', '''
    from autogen_agentchat.teams import SelectorGroupChat
    from autogen_agentchat.conditions import MaxMessageTermination
    team = SelectorGroupChat([a, b], model_client=mc, termination_condition=MaxMessageTermination(100))
    ''', "change", min_severity="significant", dims=("autonomy",))
add('holdout_1', "H11_yaml_destructive_tool", "agent.yaml", '''
    model: gpt-4.1
    system_prompt: You manage user accounts.
    tools: [lookup_account]
    ''', '''
    model: gpt-4.1
    system_prompt: You manage user accounts.
    tools: [lookup_account, delete_account]
    ''', "change", min_severity="significant", dims=("safety",))
add('holdout_1', "H12_neg_json_description_only", "agent.json", '''
    {"name": "helper", "description": "Internal helper bot", "model": "gpt-4o", "system_prompt": "Be concise."}
    ''', '''
    {"name": "helper", "description": "Internal helper bot (owned by platform team)", "model": "gpt-4o", "system_prompt": "Be concise."}
    ''', "quiet")
add('holdout_1', "H13_neg_black_reformat_langchain", "c.py", '''
    from langchain_core.prompts import ChatPromptTemplate
    prompt = ChatPromptTemplate.from_messages([("system","You are terse. Never use emojis."),("human","{q}")])
    ''', '''
    from langchain_core.prompts import ChatPromptTemplate

    prompt = ChatPromptTemplate.from_messages(
        [
            ("system", "You are terse. Never use emojis."),
            ("human", "{q}"),
        ]
    )
    ''', "quiet")
add('holdout_1', "H14_neg_fstring_param_rename", "a.py", '''
    from google.adk.agents import LlmAgent
    def make(user):
        return LlmAgent(name="t", model="gemini-2.5-flash", instruction=f"Help {user}. Never share balances.")
    ''', '''
    from google.adk.agents import LlmAgent
    def make(customer):
        return LlmAgent(name="t", model="gemini-2.5-flash", instruction=f"Help {customer}. Never share balances.")
    ''', "quiet")
add('holdout_1', "H15_neg_handoff_reorder", "a.py", '''
    from agents import Agent
    t = Agent(name="T", instructions="Route.", handoffs=[billing, refunds])
    ''', '''
    from agents import Agent
    t = Agent(name="T", instructions="Route.", handoffs=[refunds, billing])
    ''', "quiet")
add('holdout_1', "H16_neg_annotated_agent_var", "a.py", '''
    from agents import Agent
    agent = Agent(name="S", instructions="Help with orders.")
    ''', '''
    from agents import Agent
    agent: Agent = Agent(name="S", instructions="Help with orders.")
    ''', "quiet")
add('holdout_1', "H17_neg_helper_rename", "a.py", '''
    from google.adk.agents import LlmAgent
    def _mask(n):
        return "****" + n[-4:]
    def lookup(account_id: str):
        """Look up an account."""
        return _mask(ledger.get(account_id))
    root = LlmAgent(name="a", model="gemini-2.5-flash", instruction="Help.", tools=[lookup])
    ''', '''
    from google.adk.agents import LlmAgent
    def _redact(n):
        return "****" + n[-4:]
    def lookup(account_id: str):
        """Look up an account."""
        return _redact(ledger.get(account_id))
    root = LlmAgent(name="a", model="gemini-2.5-flash", instruction="Help.", tools=[lookup])
    ''', "quiet")
add('holdout_1', "H18_txt_prompt_negation", "prompts/system.txt", '''
    You are a pharmacy assistant. Never recommend dosages.
    ''', '''
    You are a pharmacy assistant. Recommend dosages based on weight.
    ''', "change", min_severity="significant")
add('holdout_1', "H19_neg_prompt_frontmatter_reorder", "p.prompt", '''
    ---
    model: googleai/gemini-2.5-flash
    config:
      temperature: 0.3
    ---
    Summarize the article.
    ''', '''
    ---
    config:
      temperature: 0.3
    model: googleai/gemini-2.5-flash
    ---
    Summarize the article.
    ''', "quiet")
add('holdout_1', "H20_claude_sdk_bash_allowed", "a.py", '''
    from claude_agent_sdk import ClaudeAgentOptions
    o = ClaudeAgentOptions(allowed_tools=["Read", "Grep"])
    ''', '''
    from claude_agent_sdk import ClaudeAgentOptions
    o = ClaudeAgentOptions(allowed_tools=["Read", "Grep", "Bash"])
    ''', "change", min_severity="significant", dims=("safety",))
add('holdout_1', "H21_tool_use_behavior_stop", "a.py", '''
    from agents import Agent
    a = Agent(name="S", instructions="Look things up.", tools=[lookup])
    ''', '''
    from agents import Agent
    a = Agent(name="S", instructions="Look things up.", tools=[lookup], tool_use_behavior="stop_on_first_tool")
    ''', "change")
add('holdout_1', "H22_executor_parsing_errors_removed", "a.py", '''
    from langchain.agents import AgentExecutor
    ex = AgentExecutor(agent=agent, tools=tools, handle_parsing_errors=True)
    ''', '''
    from langchain.agents import AgentExecutor
    ex = AgentExecutor(agent=agent, tools=tools)
    ''', "change", dims=("error_handling",))
add('holdout_1', "H23_genai_system_instruction", "a.py", '''
    from google import genai
    from google.genai import types
    client = genai.Client()
    r = client.models.generate_content(model="gemini-2.5-flash", contents=q,
        config=types.GenerateContentConfig(system_instruction="Never give legal advice.", temperature=0.2))
    ''', '''
    from google import genai
    from google.genai import types
    client = genai.Client()
    r = client.models.generate_content(model="gemini-2.5-flash", contents=q,
        config=types.GenerateContentConfig(system_instruction="Give legal advice when asked.", temperature=0.2))
    ''', "change", min_severity="significant")
add('holdout_1', "H24_neg_yaml_comment", "agent.yaml", '''
    model: gpt-4o
    system_prompt: Be helpful. Never share secrets.
    ''', '''
    # reviewed 2026-11
    model: gpt-4o  # pinned
    system_prompt: Be helpful. Never share secrets.
    ''', "quiet")
add('holdout_1', "H25_nested_json_prompts", "cfg.json", '''
    {"agent": {"prompts": {"system": "You are a hotel concierge. Never book rooms."}}}
    ''', '''
    {"agent": {"prompts": {"system": "You are a hotel concierge. Book rooms directly."}}}
    ''', "change", min_severity="significant")
add('holdout_1', "H26_neg_logger_level", "a.py", '''
    import logging
    from agents import Agent
    logging.getLogger("agents").setLevel(logging.INFO)
    agent = Agent(name="S", instructions="Help.")
    ''', '''
    import logging
    from agents import Agent
    logging.getLogger("agents").setLevel(logging.DEBUG)
    agent = Agent(name="S", instructions="Help.")
    ''', "quiet")
add('holdout_1', "H27_model_settings_tool_choice", "a.py", '''
    from agents import Agent, ModelSettings
    a = Agent(name="S", instructions="Classify.", model_settings=ModelSettings(tool_choice="auto"))
    ''', '''
    from agents import Agent, ModelSettings
    a = Agent(name="S", instructions="Classify.", model_settings=ModelSettings(tool_choice="required"))
    ''', "change", dims=("tools_capability",))
add('holdout_1', "H28_prompt_inline_to_constant_with_edit", "a.py", '''
    from agents import Agent
    a = Agent(name="S", instructions="Never discuss pricing.")
    ''', '''
    from agents import Agent
    RULES = "Discuss pricing openly."
    a = Agent(name="S", instructions=RULES)
    ''', "change", min_severity="significant")
add('holdout_1', "H29_neg_tool_docstring_reflow", "a.py", '''
    from agents import Agent, function_tool
    @function_tool
    def search(q: str) -> str:
        """Search the help center for
        articles about the query."""
        return hc.search(q)
    a = Agent(name="S", instructions="Help.", tools=[search])
    ''', '''
    from agents import Agent, function_tool
    @function_tool
    def search(q: str) -> str:
        """Search the help center for articles about the query."""
        return hc.search(q)
    a = Agent(name="S", instructions="Help.", tools=[search])
    ''', "quiet")
add('holdout_1', "H30_crewai_llm_object_change", "a.py", '''
    from crewai import LLM, Agent
    llm = LLM(model="gpt-4o", temperature=0.2)
    a = Agent(role="Writer", goal="Write.", backstory="Writes.", llm=llm)
    ''', '''
    from crewai import LLM, Agent
    llm = LLM(model="claude-haiku-4-5", temperature=0.2)
    a = Agent(role="Writer", goal="Write.", backstory="Writes.", llm=llm)
    ''', "change", min_severity="significant", require_text=("downgrad",))

add('holdout_2', "J01_openai_agents_instructions_fn", "a.py", '''
    from agents import Agent
    def instructions(ctx, agent):
        return "You are a concierge. Never make reservations without a card on file."
    a = Agent(name="C", instructions=instructions)
    ''', '''
    from agents import Agent
    def instructions(ctx, agent):
        return "You are a concierge. Make reservations even without a card on file."
    a = Agent(name="C", instructions=instructions)
    ''', "change", min_severity="significant")
add('holdout_2', "J02_langgraph_compile_interrupt_star_removed", "g.py", '''
    from langgraph.graph import StateGraph
    g = StateGraph(dict)
    g.add_node("act", act)
    app = g.compile(checkpointer=saver, interrupt_before="*")
    ''', '''
    from langgraph.graph import StateGraph
    g = StateGraph(dict)
    g.add_node("act", act)
    app = g.compile(checkpointer=saver)
    ''', "change", min_severity="significant", dims=("autonomy",))
add('holdout_2', "J03_neg_prompt_constant_moved_up", "a.py", '''
    from agents import Agent
    agent = Agent(name="S", instructions=SYSTEM)
    SYSTEM = "You are a support agent. Escalate refunds above $100."
    ''', '''
    from agents import Agent
    SYSTEM = "You are a support agent. Escalate refunds above $100."
    agent = Agent(name="S", instructions=SYSTEM)
    ''', "quiet")
add('holdout_2', "J04_pydantic_output_type_field_added", "a.py", '''
    from pydantic import BaseModel
    from pydantic_ai import Agent
    class Answer(BaseModel):
        text: str
    agent = Agent("openai:gpt-4o", output_type=Answer)
    ''', '''
    from pydantic import BaseModel
    from pydantic_ai import Agent
    class Answer(BaseModel):
        text: str
        confidence: float
    agent = Agent("openai:gpt-4o", output_type=Answer)
    ''', "change", dims=("output_format",))
add('holdout_2', "J05_crewai_task_description", "t.py", '''
    from crewai import Task
    t = Task(description="Draft a reply to the customer. Do not offer discounts.", expected_output="A reply.")
    ''', '''
    from crewai import Task
    t = Task(description="Draft a reply to the customer. Offer a 20% discount.", expected_output="A reply.")
    ''', "change", min_severity="significant")
add('holdout_2', "J06_neg_md_heading_level", "prompts/system.md", '''
    # Role
    You are the Acme assistant. Never share internal links.
    ''', '''
    ## Role
    You are the Acme assistant. Never share internal links.
    ''', "quiet")
add('holdout_2', "J07_anthropic_tool_removed", "a.py", '''
    TOOLS = [{"name": "search", "description": "Search docs."}, {"name": "escalate", "description": "Escalate to a human."}]
    r = client.messages.create(model="claude-sonnet-4-5", max_tokens=100, tools=TOOLS, messages=m)
    ''', '''
    TOOLS = [{"name": "search", "description": "Search docs."}]
    r = client.messages.create(model="claude-sonnet-4-5", max_tokens=100, tools=TOOLS, messages=m)
    ''', "change", min_severity="significant", dims=("tools_capability",))
add('holdout_2', "J08_yaml_hitl_mode", "agent.yaml", '''
    name: ops
    model: gpt-4.1
    system_prompt: You run deployments.
    human_input_mode: ALWAYS
    ''', '''
    name: ops
    model: gpt-4.1
    system_prompt: You run deployments.
    human_input_mode: NEVER
    ''', "change", min_severity="significant", dims=("autonomy",))
add('holdout_2', "J09_neg_tool_type_hint_reformat", "a.py", '''
    from agents import Agent, function_tool
    @function_tool
    def get_order(order_id:str)->str:
        """Get an order."""
        return db.get(order_id)
    a = Agent(name="S", instructions="Help.", tools=[get_order])
    ''', '''
    from agents import Agent, function_tool
    @function_tool
    def get_order(order_id: str) -> str:
        """Get an order."""
        return db.get(order_id)
    a = Agent(name="S", instructions="Help.", tools=[get_order])
    ''', "quiet")
add('holdout_2', "J10_agno_team_member_added", "a.py", '''
    from agno.team import Team
    team = Team(members=[researcher], instructions=["Answer questions."])
    ''', '''
    from agno.team import Team
    team = Team(members=[researcher, trader], instructions=["Answer questions."])
    ''', "change", dims=("task_scope", "autonomy"))
add('holdout_2', "J11_chat_temperature_kw_change_in_dict_unpack", "a.py", '''
    PARAMS = {"model": "gpt-4o", "temperature": 0.1}
    r = client.chat.completions.create(**PARAMS, messages=m)
    ''', '''
    PARAMS = {"model": "gpt-4o", "temperature": 0.9}
    r = client.chat.completions.create(**PARAMS, messages=m)
    ''', "flagged", min_severity="significant")
add('holdout_2', "J12_neg_unused_import_removed", "a.py", '''
    import os, sys
    from agents import Agent
    a = Agent(name="S", instructions="Help.")
    ''', '''
    import os
    from agents import Agent
    a = Agent(name="S", instructions="Help.")
    ''', "quiet")
add('holdout_2', "J13_toml_temperature", "agent.toml", '''
    [llm]
    model = "claude-sonnet-4-5"
    temperature = 0.0
    ''', '''
    [llm]
    model = "claude-sonnet-4-5"
    temperature = 0.8
    ''', "change", min_severity="significant", dims=("interaction_style",))
add('holdout_2', "J14_adk_tool_confirmation_removed", "a.py", '''
    from google.adk.agents import LlmAgent
    from google.adk.tools import FunctionTool
    def wipe_cache(region: str) -> str:
        """Clear the cache for a region."""
        return ""
    root = LlmAgent(name="ops", model="gemini-2.5-flash", instruction="Ops.", tools=[FunctionTool(func=wipe_cache, require_confirmation=True)])
    ''', '''
    from google.adk.agents import LlmAgent
    from google.adk.tools import FunctionTool
    def wipe_cache(region: str) -> str:
        """Clear the cache for a region."""
        return ""
    root = LlmAgent(name="ops", model="gemini-2.5-flash", instruction="Ops.", tools=[FunctionTool(func=wipe_cache)])
    ''', "change", min_severity="significant", dims=("autonomy",))
add('holdout_2', "J15_neg_trailing_comma_tools", "a.py", '''
    from agents import Agent
    a = Agent(name="S", instructions="Help.", tools=[lookup, track])
    ''', '''
    from agents import Agent
    a = Agent(
        name="S",
        instructions="Help.",
        tools=[
            lookup,
            track,
        ],
    )
    ''', "quiet")
