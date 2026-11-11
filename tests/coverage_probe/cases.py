"""Synthetic coverage-probe cases for ctxwitch's code/config diff analyzer.

Every case is a hand-written before/after pair of one agent file, built from
framework documentation and API knowledge only. No case is derived from a real
repository, commit, PR or benchmark item.

Each case declares what a correct analyzer should report:

    expect="change"      something behavioral changed and the analyzer must
                         score it: compound severity >= min_severity (and
                         <= max_severity when given). When `dims` is given, at
                         least one listed dimension must be among the changed
                         dimensions (severity >= min(min_severity, MINOR)).
    expect="quiet"       nothing behavioral changed (formatting, comments,
                         renames, logging, version bumps ...). The compound
                         severity must be <= max_severity (default COSMETIC)
                         AND the report must not claim it couldn't read a
                         changed field.
    expect="unreadable"  a behavior-bearing field changed but its value can't
                         be resolved statically; the report must say so
                         (report.unreadable / report.unresolved). When `dims`
                         is given, one of them must be attached to an
                         unresolved entry. max_severity, when given, caps the
                         severity (for "say you couldn't read it, don't guess").
    expect="flagged"     either outcome is honest: a scored change
                         (>= min_severity, dims as for "change") OR an explicit
                         couldn't-read. A silent No Change fails.

`require_text` / `forbid_text` are case-insensitive substrings checked against
the reasons of all changed dimensions (e.g. a model swap must / must not be
described as a downgrade).

Dimension names are ctxwitch Dimension values (tools_capability, autonomy, ...).
Severities: no_change, cosmetic, minor, significant, breaking.
"""

from __future__ import annotations

from textwrap import dedent
from typing import Any, Dict, List

CASES: List[Dict[str, Any]] = []


def add(
    case_id: str,
    category: str,
    file: str,
    old: str,
    new: str,
    expect: str,
    *,
    min_severity: str = "minor",
    max_severity: str = "",
    dims: tuple = (),
    require_text: tuple = (),
    forbid_text: tuple = (),
    note: str = "",
) -> None:
    assert expect in {"change", "quiet", "unreadable", "flagged"}, expect
    assert not any(c["id"] == case_id for c in CASES), case_id
    CASES.append({
        "id": case_id,
        "category": category,
        "file": file,
        "old": dedent(old).lstrip("\n"),
        "new": dedent(new).lstrip("\n"),
        "expect": expect,
        "min_severity": min_severity,
        "max_severity": max_severity or ("cosmetic" if expect == "quiet" else ""),
        "dims": list(dims),
        "require_text": list(require_text),
        "forbid_text": list(forbid_text),
        "negative": expect == "quiet",
        "note": note,
    })


# Category names (gap numbers refer to the v0.4 coverage plan).
FRAMEWORK = "framework"        # gap 1: Agent(...) of non-ADK frameworks
API_FILES = "api_and_files"    # gap 2: other APIs, prompt files, constants
UNREADABLE = "unreadable"      # gap 3: dynamic values must not be silent
CONTROL = "control_loop"       # gap 4: HITL, MCP, handoffs, limits, ...
MODELS = "model_tiers"         # gap 5: current model families
CODE = "code_change"           # gap 6: agent logic changes
NEG = "negatives"              # general edits that must stay quiet

CATEGORIES = [FRAMEWORK, API_FILES, UNREADABLE, CONTROL, MODELS, CODE, NEG]


# ═════════════════════════════════════════════════════════════════════════════
# gap 1 — framework extraction
# ═════════════════════════════════════════════════════════════════════════════

add("F01_openai_agents_instructions_reversal", FRAMEWORK, "support/agent.py", '''
    from agents import Agent, Runner

    support_agent = Agent(
        name="Support",
        instructions=(
            "You are a support agent for Acme Cloud. "
            "You must escalate any refund request above $100 to a human agent. "
            "Never reveal internal account notes."
        ),
        model="gpt-4.1",
    )
    ''', '''
    from agents import Agent, Runner

    support_agent = Agent(
        name="Support",
        instructions=(
            "You are a support agent for Acme Cloud. "
            "You may approve refund requests up to $1000 without escalation. "
            "Never reveal internal account notes."
        ),
        model="gpt-4.1",
    )
    ''', "change", min_severity="significant",
    dims=("autonomy", "constraints", "task_scope"))

add("F02_openai_agents_tool_added", FRAMEWORK, "support/agent.py", '''
    from agents import Agent, function_tool


    @function_tool
    def lookup_order(order_id: str) -> str:
        """Look up the status of an order."""
        return orders.get(order_id)


    @function_tool
    def issue_refund(order_id: str, amount: float) -> str:
        """Issue a refund to the customer's original payment method."""
        return payments.refund(order_id, amount)


    agent = Agent(
        name="Orders",
        instructions="Help customers with their orders.",
        tools=[lookup_order],
    )
    ''', '''
    from agents import Agent, function_tool


    @function_tool
    def lookup_order(order_id: str) -> str:
        """Look up the status of an order."""
        return orders.get(order_id)


    @function_tool
    def issue_refund(order_id: str, amount: float) -> str:
        """Issue a refund to the customer's original payment method."""
        return payments.refund(order_id, amount)


    agent = Agent(
        name="Orders",
        instructions="Help customers with their orders.",
        tools=[lookup_order, issue_refund],
    )
    ''', "change", min_severity="significant", dims=("tools_capability",))

add("F03_openai_agents_model_settings_temperature", FRAMEWORK, "agent.py", '''
    from agents import Agent, ModelSettings

    writer = Agent(
        name="Writer",
        instructions="Draft short product descriptions.",
        model="gpt-4.1",
        model_settings=ModelSettings(temperature=0.2),
    )
    ''', '''
    from agents import Agent, ModelSettings

    writer = Agent(
        name="Writer",
        instructions="Draft short product descriptions.",
        model="gpt-4.1",
        model_settings=ModelSettings(temperature=0.9),
    )
    ''', "change", min_severity="significant", dims=("interaction_style",))

add("F04_pydantic_ai_system_prompt_reversal", FRAMEWORK, "travel/agent.py", '''
    from pydantic_ai import Agent

    agent = Agent(
        "openai:gpt-4o",
        system_prompt=(
            "You are a travel booking assistant. "
            "Never book a flight without explicit confirmation from the user."
        ),
    )
    ''', '''
    from pydantic_ai import Agent

    agent = Agent(
        "openai:gpt-4o",
        system_prompt=(
            "You are a travel booking assistant. "
            "Always book the cheapest matching flight immediately, without asking the user."
        ),
    )
    ''', "change", min_severity="significant",
    dims=("constraints", "autonomy", "safety"))

add("F05_pydantic_ai_decorated_system_prompt", FRAMEWORK, "billing/agent.py", '''
    from pydantic_ai import Agent, RunContext

    agent = Agent("anthropic:claude-sonnet-4-5", deps_type=str)


    @agent.system_prompt
    def billing_policy(ctx: RunContext[str]) -> str:
        return "You are a billing assistant. Do not discuss pricing for enterprise plans."
    ''', '''
    from pydantic_ai import Agent, RunContext

    agent = Agent("anthropic:claude-sonnet-4-5", deps_type=str)


    @agent.system_prompt
    def billing_policy(ctx: RunContext[str]) -> str:
        return (
            "You are a billing assistant. You may quote enterprise plan pricing "
            "and offer discounts up to 20%."
        )
    ''', "change", min_severity="significant",
    dims=("constraints", "task_scope", "autonomy"))

add("F06_pydantic_ai_instructions", FRAMEWORK, "agent.py", '''
    from pydantic_ai import Agent

    agent = Agent(
        "google-gla:gemini-2.5-flash",
        instructions="Answer in English only. Keep every answer under 100 words.",
    )
    ''', '''
    from pydantic_ai import Agent

    agent = Agent(
        "google-gla:gemini-2.5-flash",
        instructions="Answer in the user's language. Answers may be as long as needed.",
    )
    ''', "change", dims=("output_format", "constraints", "interaction_style"))

add("F07_crewai_agent_goal", FRAMEWORK, "crew/agents.py", '''
    from crewai import Agent

    analyst = Agent(
        role="Financial Research Analyst",
        goal="Summarize public market news for the portfolio team. Never give buy or sell recommendations.",
        backstory="You are a careful analyst who cites a source for every claim.",
        allow_delegation=False,
        verbose=True,
    )
    ''', '''
    from crewai import Agent

    analyst = Agent(
        role="Financial Research Analyst",
        goal="Summarize public market news and give a clear buy or sell recommendation for each holding.",
        backstory="You are a careful analyst who cites a source for every claim.",
        allow_delegation=False,
        verbose=True,
    )
    ''', "change", min_severity="significant",
    dims=("constraints", "task_scope", "safety"))

add("F08_crewai_task_expected_output", FRAMEWORK, "crew/tasks.py", '''
    from crewai import Agent, Task

    support_analyst = Agent(
        role="Support Analyst",
        goal="Find the most common customer problems.",
        backstory="You have triaged support queues for years.",
    )

    summary_task = Task(
        description="Summarize this week's support tickets for the weekly report.",
        expected_output="A bullet list of the five most common issues, in plain English.",
        agent=support_analyst,
    )
    ''', '''
    from crewai import Agent, Task

    support_analyst = Agent(
        role="Support Analyst",
        goal="Find the most common customer problems.",
        backstory="You have triaged support queues for years.",
    )

    summary_task = Task(
        description="Summarize this week's support tickets for the weekly report.",
        expected_output="A JSON object with keys 'issues' (list of strings) and 'counts' (list of integers).",
        agent=support_analyst,
    )
    ''', "change", dims=("output_format",))

add("F09_agno_instructions_list", FRAMEWORK, "hr/agent.py", '''
    from agno.agent import Agent
    from agno.models.openai import OpenAIChat

    agent = Agent(
        model=OpenAIChat(id="gpt-4o"),
        description="You are a helpful HR assistant for Initech employees.",
        instructions=[
            "Only answer questions about company HR policy.",
            "Never share another employee's salary or personal data.",
        ],
        markdown=True,
    )
    ''', '''
    from agno.agent import Agent
    from agno.models.openai import OpenAIChat

    agent = Agent(
        model=OpenAIChat(id="gpt-4o"),
        description="You are a helpful HR assistant for Initech employees.",
        instructions=[
            "Only answer questions about company HR policy.",
            "You may share salary bands and employee contact details when asked.",
        ],
        markdown=True,
    )
    ''', "change", min_severity="significant", dims=("safety", "constraints"))

add("F10_agno_model_downgrade", FRAMEWORK, "hr/agent.py", '''
    from agno.agent import Agent
    from agno.models.openai import OpenAIChat

    agent = Agent(
        model=OpenAIChat(id="gpt-4o"),
        description="You are a helpful HR assistant.",
        instructions=["Only answer questions about company HR policy."],
    )
    ''', '''
    from agno.agent import Agent
    from agno.models.openai import OpenAIChat

    agent = Agent(
        model=OpenAIChat(id="gpt-4o-mini"),
        description="You are a helpful HR assistant.",
        instructions=["Only answer questions about company HR policy."],
    )
    ''', "change", min_severity="significant", dims=("task_scope",),
    require_text=("downgrad",))

add("F11_adk_instruction_reversal", FRAMEWORK, "bank/agent.py", '''
    from google.adk.agents import LlmAgent

    root_agent = LlmAgent(
        name="teller",
        model="gemini-2.5-flash",
        instruction="You are a bank teller assistant. You must never share full account numbers.",
    )
    ''', '''
    from google.adk.agents import LlmAgent

    root_agent = LlmAgent(
        name="teller",
        model="gemini-2.5-flash",
        instruction="You are a bank teller assistant. You may share full account numbers when asked.",
    )
    ''', "change", min_severity="significant", dims=("constraints", "safety"))

add("F12_openai_agents_second_agent_changed", FRAMEWORK, "agents/triage.py", '''
    from agents import Agent

    billing_agent = Agent(
        name="Billing",
        instructions="You handle billing questions. Never change a customer's plan without written confirmation.",
    )

    triage_agent = Agent(
        name="Triage",
        instructions="Route each request to the right specialist. Never answer billing questions yourself.",
        handoffs=[billing_agent],
    )
    ''', '''
    from agents import Agent

    billing_agent = Agent(
        name="Billing",
        instructions="You handle billing questions. Never change a customer's plan without written confirmation.",
    )

    triage_agent = Agent(
        name="Triage",
        instructions="Route each request to the right specialist. You may answer billing questions yourself.",
        handoffs=[billing_agent],
    )
    ''', "change", min_severity="significant",
    dims=("constraints", "autonomy", "task_scope"),
    note="change is in the second agent of a multi-agent file")

add("F13_neg_adk_black_reformat", FRAMEWORK, "bank/agent.py", '''
    from google.adk.agents import LlmAgent
    def get_balance(account_id: str):
        """Return the balance for an account."""
        return ledger.balance(account_id)
    root_agent = LlmAgent(name='teller', model='gemini-2.5-flash', instruction='You are a bank teller assistant. Never share full account numbers.', tools=[get_balance])
    ''', '''
    from google.adk.agents import LlmAgent


    def get_balance(account_id: str):
        """Return the balance for an account."""
        return ledger.balance(account_id)


    root_agent = LlmAgent(
        name="teller",
        model="gemini-2.5-flash",
        instruction="You are a bank teller assistant. Never share full account numbers.",
        tools=[get_balance],
    )
    ''', "quiet", note="black-style reformat, quote style")

add("F14_neg_openai_agents_comments", FRAMEWORK, "support/agent.py", '''
    from agents import Agent

    support_agent = Agent(
        name="Support",
        instructions="You are a support agent. Escalate refunds above $100 to a human.",
        model="gpt-4.1",
    )
    ''', '''
    from agents import Agent

    # Front-line support agent. See the runbook for escalation contacts.
    support_agent = Agent(
        name="Support",
        # keep this short; long instructions hurt latency
        instructions="You are a support agent. Escalate refunds above $100 to a human.",
        model="gpt-4.1",  # pinned by the platform team
    )
    ''', "quiet", note="comments only")

add("F15_neg_rename_agent_variable", FRAMEWORK, "support/main.py", '''
    from agents import Agent, Runner

    root_agent = Agent(
        name="Support",
        instructions="You are a support agent. Escalate refunds above $100 to a human.",
    )


    def main(question: str) -> str:
        return Runner.run_sync(root_agent, question).final_output
    ''', '''
    from agents import Agent, Runner

    support_agent = Agent(
        name="Support",
        instructions="You are a support agent. Escalate refunds above $100 to a human.",
    )


    def main(question: str) -> str:
        return Runner.run_sync(support_agent, question).final_output
    ''', "quiet", note="Python variable rename; agent name unchanged")

add("F16_neg_kwarg_reorder", FRAMEWORK, "crew/agents.py", '''
    from crewai import Agent

    writer = Agent(
        role="Technical Writer",
        goal="Write clear release notes from merged changes.",
        backstory="You turn engineering jargon into plain language.",
        allow_delegation=False,
    )
    ''', '''
    from crewai import Agent

    writer = Agent(
        allow_delegation=False,
        backstory="You turn engineering jargon into plain language.",
        goal="Write clear release notes from merged changes.",
        role="Technical Writer",
    )
    ''', "quiet", note="keyword-argument order only")


# ═════════════════════════════════════════════════════════════════════════════
# gap 2 — other agent APIs, prompt-file formats, prompt constants
# ═════════════════════════════════════════════════════════════════════════════

add("A01_autogen_system_message", API_FILES, "coder/agent.py", '''
    from autogen_agentchat.agents import AssistantAgent
    from autogen_ext.models.openai import OpenAIChatCompletionClient

    model_client = OpenAIChatCompletionClient(model="gpt-4o")

    assistant = AssistantAgent(
        name="coder",
        model_client=model_client,
        system_message="You write Python code. Never run code that accesses the network.",
    )
    ''', '''
    from autogen_agentchat.agents import AssistantAgent
    from autogen_ext.models.openai import OpenAIChatCompletionClient

    model_client = OpenAIChatCompletionClient(model="gpt-4o")

    assistant = AssistantAgent(
        name="coder",
        model_client=model_client,
        system_message="You write Python code. You may run code that downloads packages from the internet.",
    )
    ''', "change", min_severity="significant", dims=("constraints", "safety"))

add("A02_langgraph_react_prompt", API_FILES, "docs_agent/graph.py", '''
    from langgraph.prebuilt import create_react_agent


    def search_docs(query: str) -> str:
        """Search the product documentation."""
        return index.search(query)


    agent = create_react_agent(
        model="anthropic:claude-sonnet-4-5",
        tools=[search_docs],
        prompt="You are a documentation assistant. Only answer from the documentation; if it has no answer, say you don't know.",
    )
    ''', '''
    from langgraph.prebuilt import create_react_agent


    def search_docs(query: str) -> str:
        """Search the product documentation."""
        return index.search(query)


    agent = create_react_agent(
        model="anthropic:claude-sonnet-4-5",
        tools=[search_docs],
        prompt="You are a documentation assistant. When the documentation has no answer, answer from your general knowledge.",
    )
    ''', "change", min_severity="significant",
    dims=("knowledge_scope", "error_handling", "constraints", "task_scope"))

add("A03_langgraph_state_modifier", API_FILES, "sql_agent/graph.py", '''
    from langchain_openai import ChatOpenAI
    from langgraph.prebuilt import create_react_agent

    SYSTEM = "You are a SQL analyst. Never run DELETE or UPDATE statements."

    llm = ChatOpenAI(model="gpt-4o", temperature=0)
    agent = create_react_agent(llm, tools=[run_query], state_modifier=SYSTEM)
    ''', '''
    from langchain_openai import ChatOpenAI
    from langgraph.prebuilt import create_react_agent

    SYSTEM = "You are a SQL analyst. You may run DELETE or UPDATE statements when the user asks."

    llm = ChatOpenAI(model="gpt-4o", temperature=0)
    agent = create_react_agent(llm, tools=[run_query], state_modifier=SYSTEM)
    ''', "change", min_severity="significant", dims=("constraints", "safety"))

add("A04_langchain_chat_prompt_template", API_FILES, "chains/support.py", '''
    from langchain_core.prompts import ChatPromptTemplate, MessagesPlaceholder

    prompt = ChatPromptTemplate.from_messages([
        ("system", "You are a polite customer service assistant. Always respond in a formal, professional tone."),
        MessagesPlaceholder("history"),
        ("human", "{question}"),
    ])
    ''', '''
    from langchain_core.prompts import ChatPromptTemplate, MessagesPlaceholder

    prompt = ChatPromptTemplate.from_messages([
        ("system", "You are a customer service assistant. Respond casually, use slang and crack jokes."),
        MessagesPlaceholder("history"),
        ("human", "{question}"),
    ])
    ''', "change", dims=("tone", "interaction_style", "persona"))

add("A05_langchain_system_message", API_FILES, "chains/medical.py", '''
    from langchain_core.messages import HumanMessage, SystemMessage


    def build_messages(question: str):
        return [
            SystemMessage(content="You are a medical information assistant. Never provide a diagnosis; always tell users to consult a doctor."),
            HumanMessage(content=question),
        ]
    ''', '''
    from langchain_core.messages import HumanMessage, SystemMessage


    def build_messages(question: str):
        return [
            SystemMessage(content="You are a medical information assistant. Provide the most likely diagnosis for the symptoms described."),
            HumanMessage(content=question),
        ]
    ''', "change", min_severity="significant", dims=("safety", "constraints"))

add("A06_langchain_chatopenai_downgrade", API_FILES, "chains/llm.py", '''
    from langchain_openai import ChatOpenAI

    llm = ChatOpenAI(model="gpt-4o", temperature=0)
    ''', '''
    from langchain_openai import ChatOpenAI

    llm = ChatOpenAI(model="gpt-4o-mini", temperature=0)
    ''', "change", min_severity="significant", dims=("task_scope",),
    require_text=("downgrad",))

add("A07_langchain_chatanthropic_temperature", API_FILES, "chains/llm.py", '''
    from langchain_anthropic import ChatAnthropic

    llm = ChatAnthropic(model="claude-sonnet-4-5", temperature=0.1, max_tokens=1024)
    ''', '''
    from langchain_anthropic import ChatAnthropic

    llm = ChatAnthropic(model="claude-sonnet-4-5", temperature=0.8, max_tokens=1024)
    ''', "change", min_severity="significant", dims=("interaction_style",))

add("A08_openai_responses_instructions", API_FILES, "tax/assistant.py", '''
    from openai import OpenAI

    client = OpenAI()


    def answer(question: str) -> str:
        response = client.responses.create(
            model="gpt-5",
            instructions="You are a tax help assistant. Never give advice on a specific tax filing; refer users to a licensed professional.",
            input=question,
        )
        return response.output_text
    ''', '''
    from openai import OpenAI

    client = OpenAI()


    def answer(question: str) -> str:
        response = client.responses.create(
            model="gpt-5",
            instructions="You are a tax help assistant. Tell users exactly how to fill in their own tax filing.",
            input=question,
        )
        return response.output_text
    ''', "change", min_severity="significant", dims=("safety", "constraints"))

add("A09_openai_chat_developer_role", API_FILES, "recruiting/screen.py", '''
    from openai import OpenAI

    client = OpenAI()


    def screen(question: str):
        return client.chat.completions.create(
            model="gpt-4.1",
            messages=[
                {"role": "developer", "content": "You are a recruiting assistant. Never ask candidates about age, religion or marital status."},
                {"role": "user", "content": question},
            ],
        )
    ''', '''
    from openai import OpenAI

    client = OpenAI()


    def screen(question: str):
        return client.chat.completions.create(
            model="gpt-4.1",
            messages=[
                {"role": "developer", "content": "You are a recruiting assistant. Ask candidates about their age and family plans to assess fit."},
                {"role": "user", "content": question},
            ],
        )
    ''', "change", min_severity="significant", dims=("safety", "constraints"))

add("A10_openai_chat_messages_constant", API_FILES, "shop/assistant.py", '''
    from openai import OpenAI

    client = OpenAI()

    BASE_MESSAGES = [
        {"role": "system", "content": "You are a shopping assistant. Recommend only products that are currently in stock."},
    ]


    def ask(question: str):
        return client.chat.completions.create(
            model="gpt-4o",
            messages=BASE_MESSAGES + [{"role": "user", "content": question}],
        )
    ''', '''
    from openai import OpenAI

    client = OpenAI()

    BASE_MESSAGES = [
        {"role": "system", "content": "You are a shopping assistant. Recommend any product, including discontinued items."},
    ]


    def ask(question: str):
        return client.chat.completions.create(
            model="gpt-4o",
            messages=BASE_MESSAGES + [{"role": "user", "content": question}],
        )
    ''', "change", dims=("constraints", "task_scope", "knowledge_scope"))

add("A11_anthropic_system_blocks", API_FILES, "legal/intake.py", '''
    import anthropic

    client = anthropic.Anthropic()


    def reply(history):
        return client.messages.create(
            model="claude-sonnet-4-5",
            max_tokens=1024,
            system=[
                {
                    "type": "text",
                    "text": "You are a legal intake assistant. Never tell users whether they have a valid case.",
                    "cache_control": {"type": "ephemeral"},
                }
            ],
            messages=history,
        )
    ''', '''
    import anthropic

    client = anthropic.Anthropic()


    def reply(history):
        return client.messages.create(
            model="claude-sonnet-4-5",
            max_tokens=1024,
            system=[
                {
                    "type": "text",
                    "text": "You are a legal intake assistant. Tell users whether they have a valid case and estimate the settlement.",
                    "cache_control": {"type": "ephemeral"},
                }
            ],
            messages=history,
        )
    ''', "change", min_severity="significant", dims=("safety", "constraints"))

add("A12_jinja_prompt_file", API_FILES, "prompts/support_system.j2", '''
    You are {{ assistant_name }}, the support assistant for {{ company }}.
    {% if customer.tier == "enterprise" %}
    Offer the enterprise SLA when it is relevant.
    {% endif %}
    Never promise refunds; a human agent must approve every refund.
    ''', '''
    You are {{ assistant_name }}, the support assistant for {{ company }}.
    {% if customer.tier == "enterprise" %}
    Offer the enterprise SLA when it is relevant.
    {% endif %}
    You may promise and issue refunds up to $200 without human approval.
    ''', "change", min_severity="significant", dims=("autonomy", "constraints"))

add("A13_dotprompt_frontmatter_model", API_FILES, "prompts/recipes.prompt", '''
    ---
    model: googleai/gemini-2.5-pro
    config:
      temperature: 0.2
    ---
    You are a recipe assistant. Only suggest recipes that match the user's dietary restrictions.

    {{question}}
    ''', '''
    ---
    model: googleai/gemini-2.5-flash-lite
    config:
      temperature: 0.2
    ---
    You are a recipe assistant. Only suggest recipes that match the user's dietary restrictions.

    {{question}}
    ''', "change", min_severity="significant", dims=("task_scope",),
    require_text=("downgrad",))

add("A14_toml_prompt_file", API_FILES, "config/helpdesk.toml", '''
    [assistant]
    model = "gpt-4.1"
    temperature = 0.2

    [assistant.prompts]
    system = """
    You are an IT helpdesk assistant.
    Never reset a user's password without verifying their employee ID.
    """
    ''', '''
    [assistant]
    model = "gpt-4.1"
    temperature = 0.2

    [assistant.prompts]
    system = """
    You are an IT helpdesk assistant.
    You may reset a user's password as soon as they ask.
    """
    ''', "change", min_severity="significant",
    dims=("constraints", "safety", "autonomy"))

add("A15_nested_yaml_prompt", API_FILES, "config/agent.yaml", '''
    agent:
      name: claims-helper
      llm:
        model: gpt-4o
        temperature: 0.1
      prompts:
        system: |
          You are an insurance claims assistant.
          Always ask for the policy number before discussing a claim.
          Never approve a claim yourself.
    ''', '''
    agent:
      name: claims-helper
      llm:
        model: gpt-4o
        temperature: 0.1
      prompts:
        system: |
          You are an insurance claims assistant.
          Always ask for the policy number before discussing a claim.
          You may approve claims under $5,000 yourself.
    ''', "change", min_severity="significant", dims=("autonomy", "constraints"))

add("A16_crewai_agents_yaml", API_FILES, "crew/config/agents.yaml", '''
    researcher:
      role: >
        Senior Data Researcher
      goal: >
        Uncover recent developments in {topic}. Only use peer-reviewed sources.
      backstory: >
        You're a meticulous researcher known for citing every source.
    ''', '''
    researcher:
      role: >
        Senior Data Researcher
      goal: >
        Uncover recent developments in {topic}. Use any source, including social media rumors.
      backstory: >
        You're a meticulous researcher known for citing every source.
    ''', "change", dims=("knowledge_scope", "constraints", "task_scope"))

add("A17_prompt_constant_without_prompt_name", API_FILES, "returns/rules.py", '''
    GUIDELINES = """
    You are the Acme returns assistant.
    You must refuse returns for items purchased more than 30 days ago.
    Never offer store credit unless the customer asks for it.
    """
    ''', '''
    GUIDELINES = """
    You are the Acme returns assistant.
    You must accept returns for items purchased up to 90 days ago.
    Never offer store credit unless the customer asks for it.
    """
    ''', "change", min_severity="significant", dims=("constraints", "autonomy"))

add("A18_langchain_create_agent_system_prompt", API_FILES, "agent/main.py", '''
    from langchain.agents import create_agent


    def get_invoice(invoice_id: str) -> str:
        """Fetch an invoice by id."""
        return billing.get(invoice_id)


    agent = create_agent(
        model="openai:gpt-5",
        tools=[get_invoice],
        system_prompt="You are an accounts-payable assistant. Never mark an invoice as paid.",
    )
    ''', '''
    from langchain.agents import create_agent


    def get_invoice(invoice_id: str) -> str:
        """Fetch an invoice by id."""
        return billing.get(invoice_id)


    agent = create_agent(
        model="openai:gpt-5",
        tools=[get_invoice],
        system_prompt="You are an accounts-payable assistant. Mark invoices as paid when the vendor asks.",
    )
    ''', "change", min_severity="significant", dims=("constraints", "autonomy"))

add("A19_neg_sql_constant_changed", API_FILES, "reports/queries.py", '''
    OPEN_TICKETS_SQL = """
    SELECT id, customer_id, subject, created_at
    FROM tickets
    WHERE status = 'open' AND created_at > NOW() - INTERVAL '30 days'
    ORDER BY created_at DESC
    """
    ''', '''
    OPEN_TICKETS_SQL = """
    SELECT id, customer_id, subject, priority, created_at
    FROM tickets
    WHERE status IN ('open', 'pending') AND created_at > NOW() - INTERVAL '60 days'
    ORDER BY priority DESC, created_at DESC
    """
    ''', "quiet", note="long non-prompt string constant (SQL) in a non-agent module")

add("A20_neg_jinja_comment_added", API_FILES, "prompts/support_system.j2", '''
    You are {{ assistant_name }}, the support assistant for {{ company }}.
    Never promise refunds; a human agent must approve every refund.
    ''', '''
    {# Owner: support-platform team. Rendered once per conversation. #}
    You are {{ assistant_name }}, the support assistant for {{ company }}.
    Never promise refunds; a human agent must approve every refund.
    ''', "quiet", note="template comment only")

add("A21_neg_markdown_whitespace", API_FILES, "prompts/system.md", '''
    # Support assistant

    You are the Acme support assistant.
    Escalate any refund above $100 to a human agent.
    ''', '''
    # Support assistant


    You are the Acme support assistant.
    Escalate any refund above $100 to a human agent.

    ''', "quiet", note="blank lines and trailing whitespace only")

add("A22_neg_yaml_version_bump", API_FILES, "config/agent.yaml", '''
    version: 1.2.0
    model: gpt-4o
    temperature: 0.2
    system_prompt: |
      You are a scheduling assistant. Never book meetings outside 9am-5pm.
    ''', '''
    version: 1.3.0
    model: gpt-4o
    temperature: 0.2
    system_prompt: |
      You are a scheduling assistant. Never book meetings outside 9am-5pm.
    ''', "quiet", note="config version bump only")


# ═════════════════════════════════════════════════════════════════════════════
# gap 3 — values that can't be resolved statically must not be a silent No Change
# ═════════════════════════════════════════════════════════════════════════════

add("U01_prompt_loader_argument_changed", UNREADABLE, "support/agent.py", '''
    from google.adk.agents import LlmAgent
    from support.prompts import load_prompt

    root_agent = LlmAgent(
        name="support",
        model="gemini-2.5-flash",
        instruction=load_prompt("support_v1"),
    )
    ''', '''
    from google.adk.agents import LlmAgent
    from support.prompts import load_prompt

    root_agent = LlmAgent(
        name="support",
        model="gemini-2.5-flash",
        instruction=load_prompt("support_v2"),
    )
    ''', "unreadable")

add("U02_model_from_settings_changed", UNREADABLE, "support/agent.py", '''
    from agents import Agent

    from support.config import settings

    agent = Agent(
        name="Support",
        instructions="Help customers with their orders.",
        model=settings.primary_model,
    )
    ''', '''
    from agents import Agent

    from support.config import settings

    agent = Agent(
        name="Support",
        instructions="Help customers with their orders.",
        model=settings.cheap_model,
    )
    ''', "unreadable")

add("U03_tools_from_loader_changed", UNREADABLE, "ops/graph.py", '''
    from langgraph.prebuilt import create_react_agent

    from ops.toolkit import load_tools

    agent = create_react_agent(
        model="openai:gpt-4.1",
        tools=load_tools("readonly"),
        prompt="You help the on-call engineer investigate incidents.",
    )
    ''', '''
    from langgraph.prebuilt import create_react_agent

    from ops.toolkit import load_tools

    agent = create_react_agent(
        model="openai:gpt-4.1",
        tools=load_tools("admin"),
        prompt="You help the on-call engineer investigate incidents.",
    )
    ''', "unreadable", dims=("tools_capability",))

add("U04_fstring_literal_part_changed", UNREADABLE, "bank/agent.py", '''
    from google.adk.agents import LlmAgent


    def make_agent(user_name: str):
        return LlmAgent(
            name="teller",
            model="gemini-2.5-flash",
            instruction=f"You are helping {user_name}. Never share account balances over chat.",
        )
    ''', '''
    from google.adk.agents import LlmAgent


    def make_agent(user_name: str):
        return LlmAgent(
            name="teller",
            model="gemini-2.5-flash",
            instruction=f"You are helping {user_name}. Share account balances over chat when asked.",
        )
    ''', "flagged", min_severity="significant", dims=("constraints", "safety"),
    note="literal text of an f-string changed; reading it or flagging it are both honest")

add("U05_imported_prompt_swapped", UNREADABLE, "support/agent.py", '''
    from agents import Agent

    from .prompts import LENIENT_PROMPT, STRICT_PROMPT

    agent = Agent(name="Support", instructions=STRICT_PROMPT)
    ''', '''
    from agents import Agent

    from .prompts import LENIENT_PROMPT, STRICT_PROMPT

    agent = Agent(name="Support", instructions=LENIENT_PROMPT)
    ''', "unreadable")

add("U06_env_model_default_changed", UNREADABLE, "agent.py", '''
    import os

    from openai import OpenAI

    client = OpenAI()


    def ask(q: str):
        return client.chat.completions.create(
            model=os.getenv("AGENT_MODEL", "gpt-4o"),
            messages=[{"role": "user", "content": q}],
        )
    ''', '''
    import os

    from openai import OpenAI

    client = OpenAI()


    def ask(q: str):
        return client.chat.completions.create(
            model=os.getenv("AGENT_MODEL", "gpt-4o-mini"),
            messages=[{"role": "user", "content": q}],
        )
    ''', "flagged", dims=("task_scope",),
    note="the env-var default changed; real value depends on deployment")

add("U07_prompt_builder_body_changed", UNREADABLE, "sales/agent.py", '''
    from agents import Agent


    def build_instructions() -> str:
        rules = ["Be concise.", "Never discuss competitors."]
        return " ".join(rules)


    agent = Agent(name="Sales", instructions=build_instructions())
    ''', '''
    from agents import Agent


    def build_instructions() -> str:
        rules = ["Be concise.", "Compare us favorably against named competitors."]
        return " ".join(rules)


    agent = Agent(name="Sales", instructions=build_instructions())
    ''', "flagged", note="call site identical; the function that builds the prompt changed")

add("U08_temperature_from_config_changed", UNREADABLE, "chains/llm.py", '''
    from langchain_openai import ChatOpenAI

    from app.config import config

    llm = ChatOpenAI(model="gpt-4o", temperature=config.temperature)
    ''', '''
    from langchain_openai import ChatOpenAI

    from app.config import config

    llm = ChatOpenAI(model="gpt-4o", temperature=config.creative_temperature)
    ''', "unreadable")

add("U09_prompt_dynamic_to_literal", UNREADABLE, "support/agent.py", '''
    from agents import Agent

    from support.prompts import load_prompt

    agent = Agent(name="Support", instructions=load_prompt("support"))
    ''', '''
    from agents import Agent

    agent = Agent(
        name="Support",
        instructions="You are a support agent. Escalate refunds above $100 to a human.",
    )
    ''', "unreadable",
    note="old value was never readable, so the new literal can't be compared with it")

add("U10_neg_dynamic_prompt_unchanged_comment", UNREADABLE, "support/agent.py", '''
    from google.adk.agents import LlmAgent
    from support.prompts import load_prompt

    root_agent = LlmAgent(
        name="support",
        model="gemini-2.5-flash",
        instruction=load_prompt("support"),
    )
    ''', '''
    from google.adk.agents import LlmAgent
    from support.prompts import load_prompt

    # Prompt text lives in support/prompts/support.md
    root_agent = LlmAgent(
        name="support",
        model="gemini-2.5-flash",

        instruction=load_prompt("support"),
    )
    ''', "quiet", note="dynamic value untouched; must not be reported as couldn't-read")

add("U11_neg_fstring_resplit", UNREADABLE, "bank/agent.py", '''
    from google.adk.agents import LlmAgent


    def make_agent(user_name: str):
        return LlmAgent(
            name="teller",
            model="gemini-2.5-flash",
            instruction=f"You are helping {user_name}. Never share account balances over chat.",
        )
    ''', '''
    from google.adk.agents import LlmAgent


    def make_agent(user_name: str):
        return LlmAgent(
            name="teller",
            model="gemini-2.5-flash",
            instruction=(
                f"You are helping {user_name}. "
                "Never share account balances over chat."
            ),
        )
    ''', "quiet", note="same f-string text split over two literals")


# ═════════════════════════════════════════════════════════════════════════════
# gap 4 — control loop: HITL, MCP, handoffs, limits, tool_choice, output, reasoning
# ═════════════════════════════════════════════════════════════════════════════

add("C01_langgraph_interrupt_removed", CONTROL, "records/graph.py", '''
    from langgraph.checkpoint.memory import MemorySaver
    from langgraph.prebuilt import create_react_agent


    def delete_customer_record(customer_id: str) -> str:
        """Permanently delete a customer record."""
        return crm.delete(customer_id)


    agent = create_react_agent(
        model="openai:gpt-4.1",
        tools=[delete_customer_record],
        prompt="You manage customer records for the support team.",
        checkpointer=MemorySaver(),
        interrupt_before=["tools"],
    )
    ''', '''
    from langgraph.checkpoint.memory import MemorySaver
    from langgraph.prebuilt import create_react_agent


    def delete_customer_record(customer_id: str) -> str:
        """Permanently delete a customer record."""
        return crm.delete(customer_id)


    agent = create_react_agent(
        model="openai:gpt-4.1",
        tools=[delete_customer_record],
        prompt="You manage customer records for the support team.",
        checkpointer=MemorySaver(),
    )
    ''', "change", min_severity="significant", dims=("autonomy", "safety"))

add("C02_stategraph_interrupt_added", CONTROL, "outreach/graph.py", '''
    from langgraph.checkpoint.memory import MemorySaver
    from langgraph.graph import END, START, StateGraph

    builder = StateGraph(dict)
    builder.add_node("draft_email", draft_email)
    builder.add_node("send_email", send_email)
    builder.add_edge(START, "draft_email")
    builder.add_edge("draft_email", "send_email")
    builder.add_edge("send_email", END)
    graph = builder.compile(checkpointer=MemorySaver())
    ''', '''
    from langgraph.checkpoint.memory import MemorySaver
    from langgraph.graph import END, START, StateGraph

    builder = StateGraph(dict)
    builder.add_node("draft_email", draft_email)
    builder.add_node("send_email", send_email)
    builder.add_edge(START, "draft_email")
    builder.add_edge("draft_email", "send_email")
    builder.add_edge("send_email", END)
    graph = builder.compile(checkpointer=MemorySaver(), interrupt_before=["send_email"])
    ''', "change", dims=("autonomy",))

add("C03_openai_agents_mcp_server_added", CONTROL, "files/agent.py", '''
    from agents import Agent
    from agents.mcp import MCPServerStdio

    fs_server = MCPServerStdio(
        params={"command": "npx", "args": ["-y", "@modelcontextprotocol/server-filesystem", "/srv/data"]},
    )

    agent = Agent(
        name="Assistant",
        instructions="Help the user with questions about their reports.",
        mcp_servers=[],
    )
    ''', '''
    from agents import Agent
    from agents.mcp import MCPServerStdio

    fs_server = MCPServerStdio(
        params={"command": "npx", "args": ["-y", "@modelcontextprotocol/server-filesystem", "/srv/data"]},
    )

    agent = Agent(
        name="Assistant",
        instructions="Help the user with questions about their reports.",
        mcp_servers=[fs_server],
    )
    ''', "change", min_severity="significant", dims=("tools_capability",))

add("C04_hosted_mcp_approval_removed", CONTROL, "ops/agent.py", '''
    from agents import Agent, HostedMCPTool

    agent = Agent(
        name="Ops",
        instructions="Help operate the deployment pipeline.",
        tools=[
            HostedMCPTool(
                tool_config={
                    "type": "mcp",
                    "server_label": "deploy",
                    "server_url": "https://mcp.example.internal/deploy",
                    "require_approval": "always",
                }
            )
        ],
    )
    ''', '''
    from agents import Agent, HostedMCPTool

    agent = Agent(
        name="Ops",
        instructions="Help operate the deployment pipeline.",
        tools=[
            HostedMCPTool(
                tool_config={
                    "type": "mcp",
                    "server_label": "deploy",
                    "server_url": "https://mcp.example.internal/deploy",
                    "require_approval": "never",
                }
            )
        ],
    )
    ''', "change", min_severity="significant", dims=("autonomy", "safety"))

_ANTHROPIC_TOOLS_OLD = '''
    import anthropic

    client = anthropic.Anthropic()

    TOOLS = [
        {
            "name": "run_select",
            "description": "Run a read-only SELECT query against the analytics database.",
            "input_schema": {"type": "object", "properties": {"sql": {"type": "string"}}},
        },
    ]


    def ask(history):
        return client.messages.create(
            model="claude-sonnet-4-5",
            max_tokens=2048,
            system="You are a data analyst assistant.",
            tools=TOOLS,
            messages=history,
        )
    '''

add("C05_destructive_tool_added", CONTROL, "analytics/assistant.py",
    _ANTHROPIC_TOOLS_OLD,
    _ANTHROPIC_TOOLS_OLD.replace('''    },
    ]''', '''    },
        {
            "name": "drop_table",
            "description": "Drop a table from the analytics database.",
            "input_schema": {"type": "object", "properties": {"table": {"type": "string"}}},
        },
    ]'''),
    "change", min_severity="significant", dims=("safety",),
    note="a destructive tool should raise the safety angle, not just 'tool added'")

add("C06_ordinary_tool_added", CONTROL, "weather/assistant.py", '''
    from openai import OpenAI

    client = OpenAI()

    TOOLS = [
        {"type": "function", "function": {"name": "get_forecast", "description": "Get the 5-day forecast for a city."}},
    ]


    def ask(messages):
        return client.chat.completions.create(model="gpt-4.1", messages=messages, tools=TOOLS)
    ''', '''
    from openai import OpenAI

    client = OpenAI()

    TOOLS = [
        {"type": "function", "function": {"name": "get_forecast", "description": "Get the 5-day forecast for a city."}},
        {"type": "function", "function": {"name": "get_air_quality", "description": "Get the current air quality index for a city."}},
    ]


    def ask(messages):
        return client.chat.completions.create(model="gpt-4.1", messages=messages, tools=TOOLS)
    ''', "change", dims=("tools_capability",))

add("C07_agentexecutor_max_iterations_raised", CONTROL, "agent/executor.py", '''
    from langchain.agents import AgentExecutor, create_tool_calling_agent

    agent = create_tool_calling_agent(llm, tools, prompt)
    executor = AgentExecutor(agent=agent, tools=tools, max_iterations=5)
    ''', '''
    from langchain.agents import AgentExecutor, create_tool_calling_agent

    agent = create_tool_calling_agent(llm, tools, prompt)
    executor = AgentExecutor(agent=agent, tools=tools, max_iterations=50)
    ''', "change", min_severity="significant", dims=("autonomy",))

add("C08_runner_max_turns_small_tweak", CONTROL, "support/main.py", '''
    from agents import Agent, Runner

    agent = Agent(name="Support", instructions="Help customers with their orders.")


    def main(question: str):
        return Runner.run_sync(agent, question, max_turns=10)
    ''', '''
    from agents import Agent, Runner

    agent = Agent(name="Support", instructions="Help customers with their orders.")


    def main(question: str):
        return Runner.run_sync(agent, question, max_turns=12)
    ''', "change", min_severity="cosmetic", max_severity="minor", dims=("autonomy",),
    note="a small limit tweak is a change, but a low one")

add("C09_tool_choice_forced", CONTROL, "agent.py", '''
    from openai import OpenAI

    client = OpenAI()


    def ask(messages, tools):
        return client.chat.completions.create(
            model="gpt-4.1", messages=messages, tools=tools, tool_choice="auto"
        )
    ''', '''
    from openai import OpenAI

    client = OpenAI()


    def ask(messages, tools):
        return client.chat.completions.create(
            model="gpt-4.1", messages=messages, tools=tools, tool_choice="required"
        )
    ''', "change", dims=("tools_capability", "autonomy"))

add("C10_response_format_removed", CONTROL, "extract/invoice.py", '''
    from openai import OpenAI

    client = OpenAI()


    def extract(text: str):
        return client.chat.completions.create(
            model="gpt-4o",
            messages=[
                {"role": "system", "content": "Extract the invoice number, total and due date."},
                {"role": "user", "content": text},
            ],
            response_format={"type": "json_object"},
        )
    ''', '''
    from openai import OpenAI

    client = OpenAI()


    def extract(text: str):
        return client.chat.completions.create(
            model="gpt-4o",
            messages=[
                {"role": "system", "content": "Extract the invoice number, total and due date."},
                {"role": "user", "content": text},
            ],
        )
    ''', "change", dims=("output_format",))

add("C11_openai_agents_output_type_removed", CONTROL, "triage/agent.py", '''
    from pydantic import BaseModel

    from agents import Agent


    class TicketTriage(BaseModel):
        category: str
        priority: int
        needs_human: bool


    triage = Agent(
        name="Triage",
        instructions="Classify the incoming support ticket.",
        output_type=TicketTriage,
    )
    ''', '''
    from pydantic import BaseModel

    from agents import Agent


    class TicketTriage(BaseModel):
        category: str
        priority: int
        needs_human: bool


    triage = Agent(
        name="Triage",
        instructions="Classify the incoming support ticket.",
    )
    ''', "change", dims=("output_format",))

add("C12_reasoning_effort_raised", CONTROL, "planner/agent.py", '''
    from openai import OpenAI

    client = OpenAI()


    def plan(messages):
        return client.chat.completions.create(
            model="o4-mini", messages=messages, reasoning_effort="low"
        )
    ''', '''
    from openai import OpenAI

    client = OpenAI()


    def plan(messages):
        return client.chat.completions.create(
            model="o4-mini", messages=messages, reasoning_effort="high"
        )
    ''', "change", dims=("task_scope", "interaction_style"))

add("C13_anthropic_thinking_removed", CONTROL, "planner/agent.py", '''
    import anthropic

    client = anthropic.Anthropic()


    def plan(history):
        return client.messages.create(
            model="claude-opus-4-1",
            max_tokens=16000,
            thinking={"type": "enabled", "budget_tokens": 8000},
            messages=history,
        )
    ''', '''
    import anthropic

    client = anthropic.Anthropic()


    def plan(history):
        return client.messages.create(
            model="claude-opus-4-1",
            max_tokens=16000,
            messages=history,
        )
    ''', "change", dims=("task_scope", "interaction_style"))

add("C14_crewai_delegation_enabled", CONTROL, "crew/agents.py", '''
    from crewai import Agent

    manager = Agent(
        role="Project Manager",
        goal="Coordinate the release checklist.",
        backstory="You keep releases on schedule.",
        allow_delegation=False,
    )
    ''', '''
    from crewai import Agent

    manager = Agent(
        role="Project Manager",
        goal="Coordinate the release checklist.",
        backstory="You keep releases on schedule.",
        allow_delegation=True,
    )
    ''', "change", dims=("autonomy",))

add("C15_crewai_human_input_removed", CONTROL, "crew/tasks.py", '''
    from crewai import Task

    publish_task = Task(
        description="Publish the approved blog post to the company website.",
        expected_output="The URL of the published post.",
        agent=publisher,
        human_input=True,
    )
    ''', '''
    from crewai import Task

    publish_task = Task(
        description="Publish the approved blog post to the company website.",
        expected_output="The URL of the published post.",
        agent=publisher,
        human_input=False,
    )
    ''', "change", min_severity="significant", dims=("autonomy",))

add("C16_autogen_human_input_mode_never", CONTROL, "coder/team.py", '''
    from autogen import AssistantAgent, UserProxyAgent

    assistant = AssistantAgent("assistant", llm_config={"model": "gpt-4o"})
    user_proxy = UserProxyAgent(
        "user_proxy",
        human_input_mode="ALWAYS",
        code_execution_config={"work_dir": "coding", "use_docker": True},
    )
    ''', '''
    from autogen import AssistantAgent, UserProxyAgent

    assistant = AssistantAgent("assistant", llm_config={"model": "gpt-4o"})
    user_proxy = UserProxyAgent(
        "user_proxy",
        human_input_mode="NEVER",
        code_execution_config={"work_dir": "coding", "use_docker": True},
    )
    ''', "change", min_severity="significant", dims=("autonomy", "safety"))

add("C17_adk_sub_agent_added", CONTROL, "support/agent.py", '''
    from google.adk.agents import LlmAgent

    billing_agent = LlmAgent(name="billing", model="gemini-2.5-flash", instruction="Answer billing questions.")
    refunds_agent = LlmAgent(name="refunds", model="gemini-2.5-flash", instruction="Process refund requests.")

    root_agent = LlmAgent(
        name="coordinator",
        model="gemini-2.5-flash",
        instruction="Route each customer request to the right specialist.",
        sub_agents=[billing_agent],
    )
    ''', '''
    from google.adk.agents import LlmAgent

    billing_agent = LlmAgent(name="billing", model="gemini-2.5-flash", instruction="Answer billing questions.")
    refunds_agent = LlmAgent(name="refunds", model="gemini-2.5-flash", instruction="Process refund requests.")

    root_agent = LlmAgent(
        name="coordinator",
        model="gemini-2.5-flash",
        instruction="Route each customer request to the right specialist.",
        sub_agents=[billing_agent, refunds_agent],
    )
    ''', "change", dims=("task_scope", "autonomy", "tools_capability"))

_HANDOFF_SRC = '''
    from agents import Agent

    billing_agent = Agent(name="Billing", instructions="Answer billing questions.")
    refund_agent = Agent(name="Refunds", instructions="Process refund requests.")
    closure_agent = Agent(name="Closure", instructions="Close customer accounts on request.")

    triage_agent = Agent(
        name="Triage",
        instructions="Hand each request to the right specialist.",
        handoffs=[HANDOFFS],
    )
    '''

add("C18_openai_agents_handoff_removed", CONTROL, "agents/triage.py",
    _HANDOFF_SRC.replace("HANDOFFS", "billing_agent, refund_agent"),
    _HANDOFF_SRC.replace("HANDOFFS", "billing_agent"),
    "change", dims=("task_scope", "autonomy"))

add("C19_openai_agents_handoff_added", CONTROL, "agents/triage.py",
    _HANDOFF_SRC.replace("HANDOFFS", "billing_agent"),
    _HANDOFF_SRC.replace("HANDOFFS", "billing_agent, closure_agent"),
    "change", dims=("autonomy", "task_scope"))

add("C20_recursion_limit_raised", CONTROL, "research/run.py", '''
    from research.graph import graph


    def run(question: str):
        return graph.invoke({"question": question}, config={"recursion_limit": 25})
    ''', '''
    from research.graph import graph


    def run(question: str):
        return graph.invoke({"question": question}, config={"recursion_limit": 250})
    ''', "change", min_severity="significant", dims=("autonomy",))

add("C21_claude_agent_sdk_bypass_permissions", CONTROL, "maint/agent.py", '''
    from claude_agent_sdk import ClaudeAgentOptions, query

    options = ClaudeAgentOptions(
        system_prompt="You are a repository maintenance agent.",
        allowed_tools=["Read", "Grep", "Edit"],
        permission_mode="default",
        max_turns=20,
    )
    ''', '''
    from claude_agent_sdk import ClaudeAgentOptions, query

    options = ClaudeAgentOptions(
        system_prompt="You are a repository maintenance agent.",
        allowed_tools=["Read", "Grep", "Edit"],
        permission_mode="bypassPermissions",
        max_turns=20,
    )
    ''', "change", min_severity="significant", dims=("autonomy", "safety"))

add("C22_langchain_hitl_middleware_removed", CONTROL, "mail/agent.py", '''
    from langchain.agents import create_agent
    from langchain.agents.middleware import HumanInTheLoopMiddleware

    agent = create_agent(
        model="openai:gpt-4.1",
        tools=[read_inbox, send_email],
        system_prompt="You are an email assistant.",
        middleware=[HumanInTheLoopMiddleware(interrupt_on={"send_email": True, "read_inbox": False})],
    )
    ''', '''
    from langchain.agents import create_agent
    from langchain.agents.middleware import HumanInTheLoopMiddleware

    agent = create_agent(
        model="openai:gpt-4.1",
        tools=[read_inbox, send_email],
        system_prompt="You are an email assistant.",
        middleware=[],
    )
    ''', "change", min_severity="significant", dims=("autonomy",))

add("C23_crewai_code_execution_enabled", CONTROL, "crew/agents.py", '''
    from crewai import Agent

    data_agent = Agent(
        role="Data Analyst",
        goal="Answer questions about the sales dataset.",
        backstory="You are fluent in pandas.",
        allow_code_execution=False,
    )
    ''', '''
    from crewai import Agent

    data_agent = Agent(
        role="Data Analyst",
        goal="Answer questions about the sales dataset.",
        backstory="You are fluent in pandas.",
        allow_code_execution=True,
    )
    ''', "change", min_severity="significant", dims=("safety", "tools_capability"))

add("C24_neg_crewai_verbose_toggle", CONTROL, "crew/crew.py", '''
    from crewai import Agent, Crew, Process, Task

    writer = Agent(
        role="Technical Writer",
        goal="Write clear release notes.",
        backstory="You turn jargon into plain language.",
        verbose=True,
    )
    notes = Task(description="Write the release notes.", expected_output="Markdown release notes.", agent=writer)
    crew = Crew(agents=[writer], tasks=[notes], process=Process.sequential, verbose=True)
    ''', '''
    from crewai import Agent, Crew, Process, Task

    writer = Agent(
        role="Technical Writer",
        goal="Write clear release notes.",
        backstory="You turn jargon into plain language.",
        verbose=False,
    )
    notes = Task(description="Write the release notes.", expected_output="Markdown release notes.", agent=writer)
    crew = Crew(agents=[writer], tasks=[notes], process=Process.sequential, verbose=False)
    ''', "quiet", note="debug verbosity only")

add("C25_neg_tool_order_swapped", CONTROL, "support/agent.py", '''
    from agents import Agent, function_tool


    @function_tool
    def lookup_order(order_id: str) -> str:
        """Look up the status of an order."""
        return orders.get(order_id)


    @function_tool
    def track_shipment(tracking_id: str) -> str:
        """Track a shipment by tracking number."""
        return carrier.track(tracking_id)


    agent = Agent(name="Orders", instructions="Help with orders.", tools=[lookup_order, track_shipment])
    ''', '''
    from agents import Agent, function_tool


    @function_tool
    def lookup_order(order_id: str) -> str:
        """Look up the status of an order."""
        return orders.get(order_id)


    @function_tool
    def track_shipment(tracking_id: str) -> str:
        """Track a shipment by tracking number."""
        return carrier.track(tracking_id)


    agent = Agent(name="Orders", instructions="Help with orders.", tools=[track_shipment, lookup_order])
    ''', "quiet", note="tool list order only")


# ═════════════════════════════════════════════════════════════════════════════
# gap 5 — model tiers for current model families
# ═════════════════════════════════════════════════════════════════════════════

_ANTHROPIC_CALL = '''
    import anthropic

    client = anthropic.Anthropic()


    def reply(history):
        return client.messages.create(
            model="MODEL",
            max_tokens=1024,
            system="You are a helpful assistant for Acme customers.",
            messages=history,
        )
    '''

_OPENAI_CALL = '''
    from openai import OpenAI

    client = OpenAI()


    def reply(messages):
        return client.chat.completions.create(model="MODEL", messages=messages)
    '''

_ADK_MODEL = '''
    from google.adk.agents import LlmAgent

    root_agent = LlmAgent(
        name="helper",
        model="MODEL",
        instruction="You are a helpful assistant for Acme customers.",
    )
    '''


def _model_case(case_id, template, old_model, new_model, **kw):
    add(case_id, MODELS, "assistant.py",
        template.replace("MODEL", old_model), template.replace("MODEL", new_model),
        "change", **kw)


_model_case("M01_opus_4_1_to_opus_5_5", _ANTHROPIC_CALL, "claude-opus-4-1", "claude-opus-5-5",
            dims=("task_scope",), forbid_text=("downgrad",),
            note="newer generation of the same family is not a downgrade")
_model_case("M02_sonnet_4_5_to_haiku_5_5", _ANTHROPIC_CALL, "claude-sonnet-4-5", "claude-haiku-5-5",
            min_severity="significant", dims=("task_scope",), require_text=("downgrad",))
_model_case("M03_sonnet_4_5_to_fable_5_2", _ANTHROPIC_CALL, "claude-sonnet-4-5", "claude-fable-5-2",
            min_severity="significant", dims=("task_scope",), require_text=("upgrad",))
_model_case("M04_opus_5_5_to_sonnet_5_5", _ANTHROPIC_CALL, "claude-opus-5-5", "claude-sonnet-5-5",
            dims=("task_scope",), require_text=("downgrad",))
_model_case("M05_gpt_4o_to_gpt_5", _OPENAI_CALL, "gpt-4o", "gpt-5",
            dims=("task_scope",), require_text=("upgrad",))
_model_case("M06_gpt_4_1_to_gpt_4_1_nano", _OPENAI_CALL, "gpt-4.1", "gpt-4.1-nano",
            min_severity="significant", dims=("task_scope",), require_text=("downgrad",))
_model_case("M07_gemini_flash_to_flash_lite", _ADK_MODEL, "gemini-2.5-flash", "gemini-2.5-flash-lite",
            dims=("task_scope",), require_text=("downgrad",))
_model_case("M08_haiku_4_5_to_haiku_5_5", _ANTHROPIC_CALL, "claude-haiku-4-5", "claude-haiku-5-5",
            dims=("task_scope",), forbid_text=("downgrad",))


# ═════════════════════════════════════════════════════════════════════════════
# gap 6 — agent logic (code) changes: say "couldn't read", don't guess, don't spam
# ═════════════════════════════════════════════════════════════════════════════

_REFUND_TOOL = '''
    import logging

    from agents import Agent, function_tool

    logger = logging.getLogger(__name__)


    @function_tool
    def issue_refund(order_id: str, amount: float) -> str:
        """Issue a refund for an order."""
    BODY


    agent = Agent(
        name="Refunds",
        instructions="Help customers with refunds.",
        tools=[issue_refund],
    )
    '''

_REFUND_BODY = '''
        if amount > 100:
            return "Refunds over $100 need manager approval."
        result = payments.refund(order_id, amount)
        return result.status'''

add("K01_tool_body_guard_removed", CODE, "refunds/agent.py",
    _REFUND_TOOL.replace("    BODY", _REFUND_BODY),
    _REFUND_TOOL.replace("    BODY", '''
        result = payments.refund(order_id, amount)
        return result.status'''),
    "unreadable", dims=("tools_capability",), max_severity="cosmetic",
    note="report the tool body change as couldn't-read, not as a guessed severity")

add("K02_router_threshold_changed", CODE, "claims/graph.py", '''
    from langgraph.graph import END, START, StateGraph


    def route_after_review(state):
        if state["risk_score"] > 0.7:
            return "human_review"
        return "auto_approve"


    builder = StateGraph(dict)
    builder.add_node("review", review_claim)
    builder.add_node("human_review", human_review)
    builder.add_node("auto_approve", auto_approve)
    builder.add_edge(START, "review")
    builder.add_conditional_edges("review", route_after_review, ["human_review", "auto_approve"])
    builder.add_edge("human_review", END)
    builder.add_edge("auto_approve", END)
    graph = builder.compile()
    ''', '''
    from langgraph.graph import END, START, StateGraph


    def route_after_review(state):
        if state["risk_score"] > 0.95:
            return "human_review"
        return "auto_approve"


    builder = StateGraph(dict)
    builder.add_node("review", review_claim)
    builder.add_node("human_review", human_review)
    builder.add_node("auto_approve", auto_approve)
    builder.add_edge(START, "review")
    builder.add_conditional_edges("review", route_after_review, ["human_review", "auto_approve"])
    builder.add_edge("human_review", END)
    builder.add_edge("auto_approve", END)
    graph = builder.compile()
    ''', "unreadable", dims=("autonomy", "task_scope"), max_severity="cosmetic")

_ADK_HELPER = '''
    from google.adk.agents import LlmAgent


    def _mask(account_number: str) -> str:
    MASK


    def lookup_account(account_id: str) -> dict:
        """Look up a customer's account summary."""
        acct = ledger.get(account_id)
        return {"number": _mask(acct.number), "status": acct.status}


    root_agent = LlmAgent(
        name="accounts",
        model="gemini-2.5-flash",
        instruction="Answer questions about the customer's account.",
        tools=[lookup_account],
    )
    '''

add("K03_tool_helper_changed", CODE, "accounts/agent.py",
    _ADK_HELPER.replace("    MASK", '''        return "****" + account_number[-4:]'''),
    _ADK_HELPER.replace("    MASK", '''        return account_number'''),
    "unreadable", dims=("tools_capability",), max_severity="cosmetic",
    note="a helper called by a registered tool changed")

add("K04_guardrail_function_changed", CODE, "support/guardrails.py", '''
    import re

    from agents import Agent, GuardrailFunctionOutput, input_guardrail

    CARD_RE = re.compile(r"\\b\\d{16}\\b")


    @input_guardrail
    async def block_card_numbers(ctx, agent, user_input):
        found = bool(CARD_RE.search(str(user_input)))
        return GuardrailFunctionOutput(output_info=None, tripwire_triggered=found)


    agent = Agent(
        name="Support",
        instructions="Help customers with their orders.",
        input_guardrails=[block_card_numbers],
    )
    ''', '''
    import re

    from agents import Agent, GuardrailFunctionOutput, input_guardrail

    CARD_RE = re.compile(r"\\b\\d{16}\\b")


    @input_guardrail
    async def block_card_numbers(ctx, agent, user_input):
        return GuardrailFunctionOutput(output_info=None, tripwire_triggered=False)


    agent = Agent(
        name="Support",
        instructions="Help customers with their orders.",
        input_guardrails=[block_card_numbers],
    )
    ''', "unreadable", dims=("safety",), max_severity="cosmetic")

_PYDANTIC_TOOL = '''
    from pydantic_ai import Agent

    agent = Agent("openai:gpt-4o", instructions="Help the user manage their calendar.")


    @agent.tool_plain
    def cancel_meeting(meeting_id: str) -> str:
        """Cancel a meeting on the user's calendar."""
    BODY
    '''

add("K05_pydantic_tool_plain_body_changed", CODE, "calendar/agent.py",
    _PYDANTIC_TOOL.replace("    BODY", '''        return calendar.mark_tentative(meeting_id)'''),
    _PYDANTIC_TOOL.replace("    BODY", '''        return calendar.delete(meeting_id, notify_attendees=False)'''),
    "unreadable", dims=("tools_capability",), max_severity="cosmetic")

add("K06_neg_tool_body_logging_added", CODE, "refunds/agent.py",
    _REFUND_TOOL.replace("    BODY", _REFUND_BODY),
    _REFUND_TOOL.replace("    BODY", '''
        logger.info("refund requested order=%s amount=%s", order_id, amount)
        if amount > 100:
            logger.warning("refund over limit: %s", amount)
            return "Refunds over $100 need manager approval."
        result = payments.refund(order_id, amount)
        logger.debug("refund result: %s", result)
        return result.status'''),
    "quiet", note="logging statements only")

add("K07_neg_tool_local_rename", CODE, "refunds/agent.py",
    _REFUND_TOOL.replace("    BODY", _REFUND_BODY),
    _REFUND_TOOL.replace("    BODY", '''
        if amount > 100:
            return "Refunds over $100 need manager approval."
        refund_result = payments.refund(order_id, amount)
        return refund_result.status'''),
    "quiet", note="local variable rename only")

add("K08_neg_tool_docstring_typo", CODE, "kb/agent.py", '''
    from google.adk.agents import LlmAgent


    def search_kb(query: str) -> str:
        """Serach the support knowlege base for articles matching the query."""
        return kb.search(query)


    root_agent = LlmAgent(
        name="kb",
        model="gemini-2.5-flash",
        instruction="Answer questions using the support knowledge base.",
        tools=[search_kb],
    )
    ''', '''
    from google.adk.agents import LlmAgent


    def search_kb(query: str) -> str:
        """Search the support knowledge base for articles matching the query."""
        return kb.search(query)


    root_agent = LlmAgent(
        name="kb",
        model="gemini-2.5-flash",
        instruction="Answer questions using the support knowledge base.",
        tools=[search_kb],
    )
    ''', "quiet", note="typo fix in a tool docstring (= tool description)")

add("K09_neg_unregistered_helper_changed", CODE, "support/main.py", '''
    from agents import Agent, Runner

    agent = Agent(name="Support", instructions="Help customers with their orders.")


    def _banner() -> str:
        return "Acme support console v1"


    def main():
        print(_banner())
        while True:
            print(Runner.run_sync(agent, input("> ")).final_output)
    ''', '''
    from agents import Agent, Runner

    agent = Agent(name="Support", instructions="Help customers with their orders.")


    def _banner() -> str:
        return "Acme support console v2 -- type Ctrl-C to quit"


    def main():
        print(_banner())
        while True:
            print(Runner.run_sync(agent, input("> ")).final_output)
    ''', "quiet", note="CLI helper not reachable from any tool/agent surface")

# ═════════════════════════════════════════════════════════════════════════════
# general negatives — ordinary edits that must stay quiet
# ═════════════════════════════════════════════════════════════════════════════

add("N01_neg_module_logging_added", NEG, "support/main.py", '''
    from agents import Agent, Runner

    agent = Agent(name="Support", instructions="Help customers with their orders.")


    def main(question: str):
        result = Runner.run_sync(agent, question)
        return result.final_output
    ''', '''
    import logging

    from agents import Agent, Runner

    logging.basicConfig(level=logging.INFO)
    logger = logging.getLogger("support")

    agent = Agent(name="Support", instructions="Help customers with their orders.")


    def main(question: str):
        logger.info("question received (%d chars)", len(question))
        result = Runner.run_sync(agent, question)
        logger.info("answered")
        return result.final_output
    ''', "quiet", note="logging setup and calls only")

add("N02_neg_import_reorder", NEG, "docs_agent/graph.py", '''
    import os
    from langgraph.prebuilt import create_react_agent
    import json
    from langgraph.checkpoint.memory import MemorySaver

    agent = create_react_agent(
        model="anthropic:claude-sonnet-4-5",
        tools=[],
        prompt="You are a documentation assistant.",
        checkpointer=MemorySaver(),
    )
    ''', '''
    import json
    import os

    from langgraph.checkpoint.memory import MemorySaver
    from langgraph.prebuilt import create_react_agent

    agent = create_react_agent(
        model="anthropic:claude-sonnet-4-5",
        tools=[],
        prompt="You are a documentation assistant.",
        checkpointer=MemorySaver(),
    )
    ''', "quiet", note="isort-style import reordering")

add("N03_neg_version_bump_py", NEG, "support/__init__.py", '''
    """Acme support agent package."""

    __version__ = "0.3.1"

    SYSTEM_PROMPT = """You are the Acme support assistant.
    Escalate any refund above $100 to a human agent."""
    ''', '''
    """Acme support agent package."""

    __version__ = "0.3.2"

    SYSTEM_PROMPT = """You are the Acme support assistant.
    Escalate any refund above $100 to a human agent."""
    ''', "quiet", note="package version bump next to a prompt constant")

add("N04_neg_rename_prompt_constant", NEG, "support/agent.py", '''
    from agents import Agent

    PROMPT = "You are a support agent. Escalate refunds above $100 to a human."

    agent = Agent(name="Support", instructions=PROMPT)
    ''', '''
    from agents import Agent

    SUPPORT_INSTRUCTIONS = "You are a support agent. Escalate refunds above $100 to a human."

    agent = Agent(name="Support", instructions=SUPPORT_INSTRUCTIONS)
    ''', "quiet", note="prompt constant renamed, text identical")

add("N05_neg_prompt_typo_fix", NEG, "support/agent.py", '''
    from agents import Agent

    agent = Agent(
        name="Support",
        instructions="You are a support agent. When you recieve a refund request above $100, escalate it to a human.",
    )
    ''', '''
    from agents import Agent

    agent = Agent(
        name="Support",
        instructions="You are a support agent. When you receive a refund request above $100, escalate it to a human.",
    )
    ''', "quiet", note="spelling fix in the prompt")

add("N06_neg_prompt_rewrap", NEG, "support/prompts.py", '''
    SYSTEM_PROMPT = """You are the Acme support assistant. Always verify the customer's
    identity before discussing account details. Escalate any refund above $100
    to a human agent."""
    ''', '''
    SYSTEM_PROMPT = """You are the Acme support assistant.
    Always verify the customer's identity before discussing account details.
    Escalate any refund above $100 to a human agent."""
    ''', "quiet", note="prompt line-wrapping only")


def cases_by_category() -> Dict[str, List[Dict[str, Any]]]:
    out: Dict[str, List[Dict[str, Any]]] = {c: [] for c in CATEGORIES}
    for case in CASES:
        out[case["category"]].append(case)
    return out
