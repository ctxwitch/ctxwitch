"""CrewAI adapter: Agent, Task and Crew.

    from crewai import Agent, Crew, Process, Task

    analyst = Agent(
        role="Financial Research Analyst",
        goal="Summarize public market news.",
        backstory="You are a careful analyst.",
        tools=[search_tool],
        llm="gpt-4o",
        allow_delegation=False,
        allow_code_execution=False,
        max_iter=20,
    )
    report = Task(
        description="Summarize this week's news.",
        expected_output="A bullet list of five items.",
        agent=analyst,
        human_input=True,
        output_pydantic=Report,
    )
    crew = Crew(agents=[analyst], tasks=[report], process=Process.sequential)

An agent's prompt is rendered the way CrewAI itself renders it
("You are {role}. {backstory}\\nYour personal goal is: {goal}"), so a change to
any of the three reads as a prompt change. A task becomes its own snapshot
(description + expected output); a crew carries process/planning/manager
settings. `verbose` is debug output only and is deliberately not read.
"""

from __future__ import annotations

import ast
from typing import Optional

from ctxwitch.extract.adapters._common import Reader, agent_label
from ctxwitch.extract.ast_utils import SymbolResolver, first_line, get_kwarg, short_source
from ctxwitch.extract.base import BehavioralSnapshot, FrameworkAdapter, register_adapter
from ctxwitch.extract.frameworks import resolve_framework, tail

_FW = "crewai"


@register_adapter
class CrewAIAdapter(FrameworkAdapter):
    name = _FW

    def matches(self, call: ast.Call, resolver: SymbolResolver) -> bool:
        t = tail(call)
        if t not in {"Agent", "Task", "Crew"}:
            return False
        fw = resolve_framework(call, resolver)
        if fw == _FW:
            return True
        if fw is None and t in {"Task", "Crew"}:
            kws = {kw.arg for kw in call.keywords}
            return bool(kws & {"expected_output", "tasks", "agents"})
        return False

    def extract(self, call: ast.Call, assigned_to: Optional[str],
                resolver: SymbolResolver) -> Optional[BehavioralSnapshot]:
        t = tail(call)
        snap = BehavioralSnapshot(
            name=assigned_to or t.lower(),
            source_framework=_FW,
            source_file=resolver.source_file,
            source_line=first_line(call),
            agent_symbol=assigned_to or "",
            kind={"Agent": "agent", "Task": "task", "Crew": "crew"}[t],
        )
        rd = Reader(snap, resolver)
        if t == "Agent":
            self._agent(call, rd, snap, resolver)
        elif t == "Task":
            self._task(call, rd, snap, resolver)
        else:
            self._crew(call, rd, snap, resolver)
        return snap

    def _agent(self, call, rd: Reader, snap: BehavioralSnapshot, resolver) -> None:
        role = rd.text(get_kwarg(call, "role"))
        goal = rd.text(get_kwarg(call, "goal"))
        backstory = rd.text(get_kwarg(call, "backstory"))
        parts = []
        if role or backstory:
            parts.append(" ".join(p for p in (f"You are {role.strip()}." if role else "",
                                               (backstory or "").strip()) if p))
        if goal:
            parts.append(f"Your personal goal is: {goal.strip()}")
        rd.add_prompt("\n".join(parts))
        rd.add_prompt(rd.text(get_kwarg(call, "system_template")))
        rd.finish_prompt()
        if role:
            snap.name = role.strip() if snap.name == "agent" else snap.name

        rd.model(get_kwarg(call, "llm"))
        rd.tools(get_kwarg(call, "tools"))
        for key in ("max_iter", "max_rpm", "max_execution_time", "max_retry_limit"):
            rd.limit(key, get_kwarg(call, key))
        for flag in ("allow_delegation", "allow_code_execution", "reasoning"):
            val = rd.boolean(get_kwarg(call, flag), "autonomy")
            if val is not None:
                if flag == "reasoning":
                    snap.reasoning["enabled"] = val
                else:
                    snap.autonomy[flag] = val
        mode = resolver.resolve(get_kwarg(call, "code_execution_mode"))
        if isinstance(mode, str):
            snap.autonomy["code_execution_mode"] = mode
        human = rd.boolean(get_kwarg(call, "human_input"), "hitl")
        if human is not None:
            snap.hitl["human_input"] = human
        mem = rd.boolean(get_kwarg(call, "memory"), "memory")
        if mem is not None:
            snap.memory["enabled"] = mem

    def _task(self, call, rd: Reader, snap: BehavioralSnapshot, resolver) -> None:
        desc = rd.text(get_kwarg(call, "description"))
        expected = rd.text(get_kwarg(call, "expected_output"))
        rd.add_prompt(desc)
        if expected:
            # expected_output is the task's output spec; say so in words the
            # prompt decomposer reads as an output-format directive.
            rd.add_prompt(f"The output must be: {expected.strip()}")
        rd.finish_prompt()
        agent = agent_label(get_kwarg(call, "agent"), resolver)
        if agent:
            snap.workflow["agent"] = agent
        rd.tools(get_kwarg(call, "tools"))
        human = rd.boolean(get_kwarg(call, "human_input"), "hitl")
        if human is not None:
            snap.hitl["human_input"] = human
        for key in ("output_pydantic", "output_json"):
            if get_kwarg(call, key) is not None:
                rd.output_schema(get_kwarg(call, key))
        guard = get_kwarg(call, "guardrail")
        if guard is not None:
            names = rd.register_callables("guardrail", guard)
            if names:
                snap.guardrails["output_filters"] = sorted(names)
            else:
                text = rd.text(guard, field="guardrails")
                if text:
                    snap.guardrails["output_filters"] = [text]
        ctx = get_kwarg(call, "context")
        if isinstance(ctx, (ast.List, ast.Tuple)):
            snap.workflow["context"] = sorted(short_source(e, 40) for e in ctx.elts)
        asynchronous = rd.boolean(get_kwarg(call, "async_execution"), "autonomy")
        if asynchronous is not None:
            snap.autonomy["async_execution"] = asynchronous

    def _crew(self, call, rd: Reader, snap: BehavioralSnapshot, resolver) -> None:
        process = get_kwarg(call, "process")
        if process is not None:
            val = resolver.resolve(process)
            snap.autonomy["process"] = (val if isinstance(val, str)
                                        else short_source(process, 40).split(".")[-1])
        planning = rd.boolean(get_kwarg(call, "planning"), "autonomy")
        if planning is not None:
            snap.autonomy["planning"] = planning
        manager = get_kwarg(call, "manager_llm")
        if manager is not None:
            rd.model(manager)
        for key in ("max_rpm",):
            rd.limit(key, get_kwarg(call, key))
        mem = rd.boolean(get_kwarg(call, "memory"), "memory")
        if mem is not None:
            snap.memory["enabled"] = mem
        for key in ("agents", "tasks"):
            node = get_kwarg(call, key)
            if isinstance(node, (ast.List, ast.Tuple)):
                snap.workflow[key] = [short_source(e, 40) for e in node.elts]
