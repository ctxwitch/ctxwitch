"""AutoGen adapter — AgentChat (v0.4+) and the classic v0.2 / AG2 API.

    # AgentChat
    model_client = OpenAIChatCompletionClient(model="gpt-4o")
    assistant = AssistantAgent(name="coder", model_client=model_client,
                               tools=[run_query], system_message="You write SQL.",
                               reflect_on_tool_use=True, max_tool_iterations=5)
    team = RoundRobinGroupChat([assistant, critic], max_turns=10,
                               termination_condition=MaxMessageTermination(20))

    # v0.2 / AG2
    assistant = AssistantAgent("assistant", system_message="...",
                               llm_config={"model": "gpt-4o", "temperature": 0})
    user_proxy = UserProxyAgent("user", human_input_mode="ALWAYS",
                                max_consecutive_auto_reply=10,
                                code_execution_config={"work_dir": "coding", "use_docker": True})

`human_input_mode` is the human-in-the-loop switch (ALWAYS > TERMINATE >
NEVER); `code_execution_config` decides whether the agent can execute code
(and whether inside Docker).
"""

from __future__ import annotations

import ast
from typing import Optional

from ctxwitch.extract.adapters._common import Reader
from ctxwitch.extract.ast_utils import (
    UNRESOLVED,
    SymbolResolver,
    first_line,
    get_arg,
    get_kwarg,
)
from ctxwitch.extract.base import BehavioralSnapshot, FrameworkAdapter, register_adapter
from ctxwitch.extract.frameworks import resolve_framework, tail

_FW = "autogen"
_AGENTS = {"AssistantAgent", "UserProxyAgent", "ConversableAgent", "CodeExecutorAgent",
           "SocietyOfMindAgent", "GPTAssistantAgent"}
_TEAMS = {"RoundRobinGroupChat", "SelectorGroupChat", "Swarm", "MagenticOneGroupChat",
          "GroupChat", "GroupChatManager"}


@register_adapter
class AutoGenAdapter(FrameworkAdapter):
    name = _FW

    def matches(self, call: ast.Call, resolver: SymbolResolver) -> bool:
        t = tail(call)
        if t in _AGENTS or t in _TEAMS:
            return resolve_framework(call, resolver) == _FW
        if t == "initiate_chat":
            return get_kwarg(call, "max_turns") is not None
        return False

    def extract(self, call: ast.Call, assigned_to: Optional[str],
                resolver: SymbolResolver) -> Optional[BehavioralSnapshot]:
        t = tail(call)
        name_val, ok = resolver.resolve_str(get_arg(call, 0, "name"))
        snap = BehavioralSnapshot(
            name=name_val if ok and t in _AGENTS else (assigned_to or t),
            source_framework=_FW,
            source_file=resolver.source_file,
            source_line=first_line(call),
            agent_symbol=assigned_to or "",
            kind="agent" if t in _AGENTS else ("run" if t == "initiate_chat" else "crew"),
        )
        rd = Reader(snap, resolver)
        if t == "initiate_chat":
            snap.name = f"initiate_chat@{assigned_to or 'chat'}"
            rd.limit("max_turns", get_kwarg(call, "max_turns"))
            return snap
        if t in _TEAMS:
            self._team(call, rd, snap, resolver)
            return snap

        rd.add_prompt(rd.text(get_kwarg(call, "system_message")))
        rd.finish_prompt()
        rd.model(get_kwarg(call, "model_client"))
        self._llm_config(get_kwarg(call, "llm_config"), rd, snap, resolver)
        rd.tools(get_kwarg(call, "tools"))
        rd.handoffs(get_kwarg(call, "handoffs"))
        rd.output_schema(get_kwarg(call, "output_content_type"))
        for key in ("max_tool_iterations", "max_consecutive_auto_reply"):
            rd.limit(key, get_kwarg(call, key))
        reflect = rd.boolean(get_kwarg(call, "reflect_on_tool_use"), "autonomy")
        if reflect is not None:
            snap.autonomy["reflect_on_tool_use"] = reflect

        mode = get_kwarg(call, "human_input_mode")
        if mode is not None:
            val = resolver.resolve(mode)
            if isinstance(val, str):
                snap.hitl["human_input_mode"] = val.upper()
            else:
                rd.dynamic("hitl", mode)
        elif t == "UserProxyAgent" and get_kwarg(call, "input_func") is None:
            snap.hitl["human_input_mode"] = "ALWAYS"  # v0.2 default for UserProxyAgent

        code_cfg = get_kwarg(call, "code_execution_config")
        if code_cfg is not None:
            val = resolver.resolve(code_cfg)
            if val is False:
                snap.autonomy["code_execution"] = "off"
            elif isinstance(val, dict):
                docker = val.get("use_docker")
                snap.autonomy["code_execution"] = (
                    "sandboxed" if docker not in (False, None, UNRESOLVED) else "local"
                )
            else:
                rd.dynamic("autonomy", code_cfg)
        executor = get_kwarg(call, "code_executor")
        if executor is not None:
            ex = resolver.binding(executor) if isinstance(executor, ast.Name) else executor
            kind = tail(ex) if isinstance(ex, ast.Call) else ""
            snap.autonomy["code_execution"] = "sandboxed" if "Docker" in kind else "local"
        return snap

    def _llm_config(self, node, rd: Reader, snap: BehavioralSnapshot, resolver) -> None:
        if node is None:
            return
        val = resolver.resolve(node)
        if val is False:
            snap.autonomy["llm"] = "off"
            return
        if not isinstance(val, dict):
            rd.dynamic("model", node)
            return
        cfg = val
        lst = val.get("config_list")
        if isinstance(lst, list) and lst and isinstance(lst[0], dict):
            cfg = {**lst[0], **{k: v for k, v in val.items() if k != "config_list"}}
        if isinstance(cfg.get("model"), str):
            snap.model = cfg["model"]
        temp = cfg.get("temperature")
        if isinstance(temp, (int, float)) and not isinstance(temp, bool):
            snap.temperature = float(temp)
        maxt = cfg.get("max_tokens")
        if isinstance(maxt, int) and not isinstance(maxt, bool):
            snap.max_tokens = maxt

    def _team(self, call, rd: Reader, snap: BehavioralSnapshot, resolver) -> None:
        participants = get_arg(call, 0, "participants") or get_kwarg(call, "agents")
        rd.handoffs(participants)
        for key in ("max_turns", "max_round", "max_stalls"):
            rd.limit(key, get_kwarg(call, key))
        term = get_kwarg(call, "termination_condition")
        if term is not None:
            for sub in ast.walk(term):
                if isinstance(sub, ast.Call) and tail(sub) == "MaxMessageTermination":
                    rd.limit("max_messages", get_arg(sub, 0, "max_messages"))
        rd.model(get_kwarg(call, "model_client"))
        sel = get_kwarg(call, "selector_prompt")
        if sel is not None:
            rd.add_prompt(rd.text(sel))
            rd.finish_prompt()
