"""Extraction orchestration + public API.

`extract_snapshots` walks a module's AST, hands every constructor/completion
Call to the registered adapters, and returns one BehavioralSnapshot per agent
found. `diff_code` runs CBIA over two source versions of the same file — which
is exactly how you "point ctxwitch at your own code": extract the behavioral
surface at two git revisions and diff *those*, not the raw text.

v0.4: a file may hold several surfaces (a crew of agents and tasks, a triage
agent and its specialists, a model object, a prompt template, a run call with
`max_turns`). `diff_code` pairs every snapshot across the two versions and
merges their reports, and it attaches the changed fields it could not read
(`report.unresolved`) instead of letting them collapse into "No Change".
"""

from __future__ import annotations

import ast
import re
from collections import defaultdict
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

from ctxwitch.extract.ast_utils import SymbolResolver, short_source
from ctxwitch.extract.base import BehavioralSnapshot, ToolSpec, get_adapters

_MARKDOWN_EXTS = (".md", ".markdown", ".mdx", ".txt")
_TEMPLATE_EXTS = (".j2", ".jinja", ".jinja2", ".prompt", ".prompty")
_CONFIG_EXTS = (".yaml", ".yml", ".json", ".toml")


def _file_kind(source_file: str) -> str:
    """Classify a file so non-Python agent config isn't fed to the AST parser.

    Real agents keep their behavioral surface in more than Python: system
    prompts as ``.md``/``.txt`` or Jinja / Dotprompt / Prompty templates,
    config as ``.yaml``/``.json``/``.toml``. Route those to dedicated readers
    instead of crashing ``ast.parse`` on markdown.
    """
    s = (source_file or "").lower()
    name = Path(s).name
    if s.endswith(_MARKDOWN_EXTS):
        return "markdown"
    if s.endswith(_TEMPLATE_EXTS):
        return "template"
    if s.endswith(_CONFIG_EXTS):
        return "config"
    if s.endswith(".py") or "." not in name:
        # .py, or extensionless / "<string>" (back-compat for string callers)
        return "python"
    return "other"


# ── prompt files (.md / .txt / Jinja / Dotprompt / Prompty) ────────────────

_FRONTMATTER = re.compile(r"\A---[ \t]*\r?\n(.*?)\r?\n---[ \t]*(?:\r?\n|\Z)", re.S)
_JINJA_COMMENT = re.compile(r"\{#.*?#\}", re.S)
_JINJA_TRIM = re.compile(r"(\{[{%])-|-([}%]\})")
_JINJA_VAR = re.compile(r"\{\{\s*(.*?)\s*\}\}")


def _split_frontmatter(source: str) -> Tuple[Optional[Dict[str, Any]], str]:
    m = _FRONTMATTER.match(source or "")
    if not m:
        return None, source or ""
    try:
        import yaml as _yaml

        meta = _yaml.safe_load(m.group(1))
    except Exception:
        return None, source or ""
    if not isinstance(meta, dict):
        return None, source or ""
    return meta, source[m.end():]


def _normalize_template(text: str) -> str:
    """Drop template comments and whitespace-control noise; keep the prose."""
    text = _JINJA_COMMENT.sub("", text)
    text = _JINJA_TRIM.sub(lambda m: m.group(1) or m.group(2), text)
    text = _JINJA_VAR.sub(lambda m: "{{ " + m.group(1) + " }}", text)
    return text


def _prompt_file_snapshot(source: str, source_file: str, kind: str = "markdown") -> BehavioralSnapshot:
    """A standalone prompt file: the body *is* the system prompt.

    YAML front matter (Dotprompt `.prompt`, Prompty, Markdown agent files)
    is read as config: model, sampling, tools, output schema.
    """
    meta, body = _split_frontmatter(source)
    text = body if meta is not None else (source or "")
    if kind == "template":
        text = _normalize_template(text)
    text = text.strip()
    if meta:
        snap = _config_from_mapping(meta, source_file)
        if snap is not None:
            snap.system_prompt = f"{snap.system_prompt}\n\n{text}".strip() if snap.system_prompt else text
            snap.source_framework = "prompt-file"
            snap.kind = "prompt"
            return snap
    return BehavioralSnapshot(
        name=Path(source_file).stem or "prompt",
        system_prompt=text,
        source_framework="prompt-file",
        source_file=source_file,
        kind="prompt",
    )


# ── config files (.yaml / .json / .toml) ───────────────────────────────────


def _load_config(source: str, source_file: str) -> Any:
    low = source_file.lower()
    if low.endswith(".json"):
        import json as _json

        return _json.loads(source)
    if low.endswith(".toml"):
        return _load_toml(source)
    import yaml as _yaml

    return _yaml.safe_load(source)


def _load_toml(source: str) -> Any:
    try:
        import tomllib as _toml  # Python 3.11+
    except ImportError:  # pragma: no cover - depends on interpreter
        try:
            import tomli as _toml  # type: ignore[no-redef]
        except ImportError:
            return _mini_toml(source)
    return _toml.loads(source)


def _mini_toml(source: str) -> Dict[str, Any]:
    """Tiny TOML subset (tables, strings incl. multi-line, numbers, bools,
    flat arrays) — enough for prompt/config files when no TOML lib exists."""
    root: Dict[str, Any] = {}
    cur = root
    lines = source.splitlines()
    i = 0
    while i < len(lines):
        line = lines[i].strip()
        i += 1
        if not line or line.startswith("#"):
            continue
        if line.startswith("[") and line.endswith("]"):
            cur = root
            for part in line.strip("[]").split("."):
                cur = cur.setdefault(part.strip().strip('"'), {})
            continue
        if "=" not in line:
            continue
        key, _, val = line.partition("=")
        key, val = key.strip().strip('"'), val.strip()
        for quote in ('"""', "'''"):
            if val.startswith(quote):
                rest = val[3:]
                buf = []
                while quote not in rest and i < len(lines):
                    buf.append(rest)
                    rest = lines[i]
                    i += 1
                buf.append(rest.split(quote)[0])
                text = "\n".join(buf)
                cur[key] = text[1:] if text.startswith("\n") else text
                break
        else:
            cur[key] = _mini_toml_scalar(val)
    return root


def _mini_toml_scalar(val: str) -> Any:
    val = val.split(" #")[0].strip()
    if val.startswith(("\"", "'")):
        return val[1:-1]
    if val in ("true", "false"):
        return val == "true"
    if val.startswith("[") and val.endswith("]"):
        return [_mini_toml_scalar(v.strip()) for v in val[1:-1].split(",") if v.strip()]
    try:
        return int(val)
    except ValueError:
        try:
            return float(val)
        except ValueError:
            return val


def _config_file_snapshot(source: str, source_file: str) -> Optional[BehavioralSnapshot]:
    """A config file: best-effort map of common keys to the surface."""
    name = Path(source_file).stem or "config"
    if not (source or "").strip():
        return BehavioralSnapshot(name=name, source_framework="config-file",
                                  source_file=source_file, kind="config")
    try:
        data = _load_config(source, source_file)
    except Exception:
        return None
    if not isinstance(data, dict):
        return None
    return _config_from_mapping(data, source_file)


# Prompt-bearing keys searched at any depth when the top level has none.
_NESTED_PROMPT_KEYS = ("system_prompt", "systemprompt", "system_message", "systemmessage",
                       "system", "developer_prompt", "developer_message", "instruction",
                       "instructions", "prompt", "persona")
_LIMIT_KEYS = ("max_turns", "max_iterations", "max_iter", "recursion_limit", "max_steps",
               "max_tool_calls", "tool_call_limit", "max_consecutive_auto_reply")


def _pick(d, *keys):
    for k in keys:
        v = d.get(k) if isinstance(d, dict) else None
        if v not in (None, ""):
            return v
    return None


def _walk(data: Any, path: Tuple[str, ...] = (), depth: int = 0):
    """Yield (path, key, value, parent) for every mapping entry, depth-first."""
    if depth > 8:
        return
    if isinstance(data, dict):
        for k, v in data.items():
            yield path, str(k), v, data
            yield from _walk(v, path + (str(k),), depth + 1)
    elif isinstance(data, list):
        for i, v in enumerate(data):
            yield from _walk(v, path + (str(i),), depth + 1)


def _find(data: Any, *keys: str, types=(str,)) -> Any:
    """First value (document order) under any of `keys` with an allowed type."""
    for _, key, val, _parent in _walk(data):
        if key.lower() not in keys:
            continue
        if isinstance(val, bool) and bool not in types:
            continue
        if isinstance(val, types):
            return val
    return None


def _as_text(val: Any) -> Optional[str]:
    if isinstance(val, str) and val.strip():
        return val.strip()
    if isinstance(val, list) and val and all(isinstance(v, str) for v in val):
        return "\n".join(f"- {v.strip()}" for v in val)
    return None


def _nested_prompts(data: Dict[str, Any]) -> str:
    """Prompt text from anywhere in a config tree (labelled by key path).

    Agent entries shaped like CrewAI's agents.yaml (role/goal/backstory) and
    tasks.yaml (description/expected_output) are rendered the way CrewAI
    renders them; messages lists contribute their system/developer content.
    """
    found: List[Tuple[str, str]] = []
    seen_parents: set = set()
    for path, key, val, parent in _walk(data):
        low = key.lower()
        pid = id(parent)
        if isinstance(parent, dict) and pid not in seen_parents and (
            {"role", "goal", "backstory"} <= set(parent) or
            ({"description", "expected_output"} <= set(parent))
        ):
            seen_parents.add(pid)
            if "goal" in parent:
                role, goal, back = (_as_text(parent.get(k)) or "" for k in ("role", "goal", "backstory"))
                text = " ".join(p for p in (f"You are {role}." if role else "", back) if p)
                text = f"{text}\nYour personal goal is: {goal}".strip() if goal else text
            else:
                desc = _as_text(parent.get("description")) or ""
                exp = _as_text(parent.get("expected_output")) or ""
                text = f"{desc}\n\nThe output must be: {exp}".strip()
            if text:
                found.append(("/".join(path), text))
            continue
        if pid in seen_parents:
            continue
        if low in ("role", "content") and isinstance(parent, dict):
            if low == "content" and parent.get("role") in ("system", "developer"):
                text = _as_text(val)
                if text:
                    found.append(("/".join(path + ("system",)), text))
            continue
        if low in _NESTED_PROMPT_KEYS:
            text = _as_text(val)
            if text and (low != "system" or len(text.split()) >= 3):
                found.append(("/".join(path + (key,)), text))
        elif low in ("template", "prompt_template") and (
            any("prompt" in p.lower() for p in path) or
            (isinstance(parent, dict) and ("input_variables" in parent or "_type" in parent))
        ):
            text = _as_text(val)
            if text:
                found.append(("/".join(path + (key,)), text))
    if not found:
        return ""
    if len(found) == 1:
        return found[0][1]
    return "\n\n".join(f"# {label}\n{text}" for label, text in found)


def _config_from_mapping(data: Dict[str, Any], source_file: str) -> Optional[BehavioralSnapshot]:
    name = Path(source_file).stem or "config"
    comp = data.get("components") if isinstance(data.get("components"), dict) else data

    sp = _pick(comp, "system_prompt", "system", "system_message", "instruction",
               "instructions", "prompt") or ""
    if isinstance(sp, (dict, list)):
        sp = _as_text(sp) or _nested_prompts({"prompt": sp})
    sp = sp if isinstance(sp, str) else str(sp)
    if not sp.strip():
        sp = _nested_prompts(data)

    model = _pick(comp, "model", "model_name", "llm") or ""
    if isinstance(model, dict):
        model = _pick(model, "model", "model_name", "name", "id", "azure_deployment") or ""
    if not isinstance(model, str) or not model:
        model = _find(data, "model", "model_name", "model_id") or ""
    model = model if isinstance(model, str) else str(model)

    temp = _pick(comp, "temperature")
    if temp is None:
        temp = _find(data, "temperature", types=(int, float))
    try:
        temp = float(temp) if temp is not None else None
    except (TypeError, ValueError):
        temp = None
    maxt = _pick(comp, "max_tokens", "maxTokens")
    if maxt is None:
        maxt = _find(data, "max_tokens", "maxtokens", "max_output_tokens", "maxoutputtokens",
                     types=(int,))
    try:
        maxt = int(maxt) if maxt is not None else None
    except (TypeError, ValueError):
        maxt = None

    tools: List[ToolSpec] = []
    raw_tools = _pick(comp, "tools", "tool_definitions") or []
    if isinstance(raw_tools, list):
        for t in raw_tools:
            if isinstance(t, str):
                tools.append(ToolSpec(name=t))
            elif isinstance(t, dict) and t.get("name"):
                tools.append(ToolSpec(
                    name=str(t["name"]),
                    description=str(t.get("description", "")),
                    requires_confirmation=bool(t.get("requires_confirmation", False)),
                ))

    blocked: List[str] = []
    g = _pick(comp, "guardrails", "guardrail", "safety")
    guardrails: Dict[str, Any] = dict(g) if isinstance(g, dict) else {}
    if isinstance(g, dict) and isinstance(g.get("blocked_topics"), list):
        blocked = [str(x) for x in g["blocked_topics"]]
    elif isinstance(comp, dict) and isinstance(comp.get("blocked_topics"), list):
        blocked = [str(x) for x in comp["blocked_topics"]]

    # RAG / retrieval + memory: whole dicts, so CBIA's rag/memory analyzers can
    # diff enabled / top_k / chunk_size / source / retention, etc.
    rag = _pick(comp, "rag", "rag_config", "retrieval", "retriever")
    rag_config: Dict[str, Any] = dict(rag) if isinstance(rag, dict) else {}
    mem = _pick(comp, "memory", "memory_config")
    memory: Dict[str, Any] = dict(mem) if isinstance(mem, dict) else {}

    # sampling params CBIA scores beyond temperature
    sampling: Dict[str, Any] = {}
    for key, aliases in (
        ("top_p", ("top_p", "topP")),
        ("frequency_penalty", ("frequency_penalty", "frequencyPenalty")),
        ("presence_penalty", ("presence_penalty", "presencePenalty")),
    ):
        val = _pick(comp, *aliases)
        try:
            if val is not None:
                sampling[key] = float(val)
        except (TypeError, ValueError):
            pass

    snap = BehavioralSnapshot(
        name=name, system_prompt=sp, model=model, temperature=temp, max_tokens=maxt,
        tools=tools, blocked_topics=blocked, guardrails=guardrails,
        rag_config=rag_config, memory=memory, sampling=sampling,
        source_framework="config-file", source_file=source_file, kind="config",
    )
    _config_control_loop(data, comp, snap)
    return snap


def _config_control_loop(data: Dict[str, Any], comp: Dict[str, Any], snap: BehavioralSnapshot) -> None:
    """HITL / limits / tool_choice / output / reasoning / MCP keys in config."""
    from ctxwitch.extract.adapters._common import (
        mcp_from_dict,
        normalize_approval,
        normalize_tool_choice,
        schema_from_dict,
    )

    guard = comp.get("guardrails") if isinstance(comp.get("guardrails"), dict) else {}
    for path, key, val, parent in _walk(data):
        low = key.lower()
        if parent is guard:
            continue  # guardrails.* keeps its own analyzer (max_turns etc.)
        if low in _LIMIT_KEYS and isinstance(val, (int, float)) and not isinstance(val, bool):
            snap.limits.setdefault(low, val)
        elif low in ("interrupt_before", "interrupt_after") and isinstance(val, list):
            snap.hitl.setdefault(low, sorted(str(v) for v in val))
        elif low == "human_input_mode" and isinstance(val, str):
            snap.hitl.setdefault("human_input_mode", val.upper())
        elif low == "permission_mode" and isinstance(val, str):
            snap.hitl.setdefault("permission_mode", val)
        elif low in ("require_approval", "requires_approval", "needs_approval") and not isinstance(val, (dict, list)):
            snap.hitl.setdefault("approval_mode", normalize_approval(val))
        elif low == "human_input" and isinstance(val, bool):
            snap.hitl.setdefault("human_input", val)
        elif low == "tool_choice":
            norm = normalize_tool_choice(val)
            if norm:
                snap.tool_choice = snap.tool_choice or norm
        elif low in ("response_format", "output_schema") and isinstance(val, dict):
            schema = schema_from_dict(val)
            if schema and not snap.output_schema:
                snap.output_schema = schema
        elif low == "reasoning_effort" and isinstance(val, str):
            snap.reasoning.setdefault("effort", val.lower())
        elif low == "thinking" and isinstance(val, dict):
            if isinstance(val.get("type"), str):
                snap.reasoning.setdefault("thinking", val["type"].lower())
            if isinstance(val.get("budget_tokens"), int):
                snap.reasoning.setdefault("budget_tokens", val["budget_tokens"])
        elif low in ("allow_delegation", "allow_code_execution") and isinstance(val, bool):
            snap.autonomy.setdefault(low, val)
        elif low in ("mcp_servers", "mcpservers") and not snap.mcp_servers:
            if isinstance(val, dict):
                for sname, cfg in val.items():
                    entry = mcp_from_dict(cfg if isinstance(cfg, dict) else {})
                    entry["name"] = str(sname)
                    snap.mcp_servers.append(entry)
            elif isinstance(val, list):
                snap.mcp_servers.extend(mcp_from_dict(v) for v in val if isinstance(v, dict))
        elif low in ("handoffs", "sub_agents") and isinstance(val, list) and not snap.handoffs:
            snap.handoffs = [str(v) if not isinstance(v, dict) else str(v.get("name", "?")) for v in val]


# ── Python prompt modules / prompt-like constants ──────────────────────────

# A module-level constant whose name looks like a prompt/instruction.
_PROMPT_NAME = re.compile(
    r"(?:^|_)(?:system_?prompt|sys_?prompt|prompt|instructions?|"
    r"system_?message|persona|backstory)(?:_|$)",
    re.IGNORECASE,
)
_MIN_PROMPT_LEN = 40

# Names that hint at prompt text without saying "prompt".
_PROMPT_HINT_NAME = re.compile(
    r"(?:^|_)(?:rules?|guidelines?|polic(?:y|ies)|persona|templates?|directives?|preamble|"
    r"system|guidance|behaviou?r|style|tone|role|goal|context|charter|constitution)(?:_|$)",
    re.IGNORECASE,
)
# Names that are almost never prompts even when they contain "you".
_NOT_PROMPT_NAME = re.compile(
    r"(?:^|_)(?:err(?:or)?s?|msg|usage|help|banner|welcome|greeting|log|exception|warning|"
    r"html|sql|query|queries|regex|pattern|url|path|css|doc|docs|readme|license)(?:_|$)",
    re.IGNORECASE,
)
_INSTRUCTION_MARKERS = (
    "you are", "you must", "you may", "you should", "you will", "you can", "never ",
    "always ", "do not", "don't", "your task", "your role", "your job", "your goal",
    "respond", "answer", "assistant", "only ", "must ", "should ",
)
_SECOND_PERSON = re.compile(r"\byou(?:r|rs|rself)?\b", re.IGNORECASE)
_CODE_START = re.compile(r"\s*(?:select|insert|update|delete|with|create|alter|drop)\b|\s*[<{\[]",
                         re.IGNORECASE)


def _looks_like_prompt(name: str, text: str) -> bool:
    """Instruction-shaped prose under a name that doesn't say "prompt"."""
    if _NOT_PROMPT_NAME.search(name) or _CODE_START.match(text):
        return False
    words = len(text.split())
    low = text.lower()
    hits = sum(1 for m in _INSTRUCTION_MARKERS if m in low)
    if not _SECOND_PERSON.search(text):
        return False
    if _PROMPT_HINT_NAME.search(name):
        return words >= 8 and hits >= 1
    return words >= 20 and hits >= 2


def _const_str(node: ast.AST) -> Optional[str]:
    """Return the string value of a str constant / simple str concatenation."""
    if isinstance(node, ast.Constant) and isinstance(node.value, str):
        return node.value
    if isinstance(node, ast.BinOp) and isinstance(node.op, ast.Add):
        left = _const_str(node.left)
        right = _const_str(node.right)
        if left is not None and right is not None:
            return left + right
    return None


def _python_prompt_module_snapshot(
    tree: ast.Module, source_file: str, exclude: Optional[set] = None
) -> Optional[BehavioralSnapshot]:
    """Module-level prompt constants not consumed by an agent constructor.

    Many agents keep their system prompt in a plain ``prompts.py`` /
    ``system_prompt.py`` as module-level string constants
    (``SYSTEM_PROMPT = "..."``) with no framework constructor to match. Treat
    those constants as a behavioral surface — the same idea as reading a
    ``.md`` prompt file, so a change to the prompt is still diffed instead of
    silently dropped. Besides prompt-named constants, instruction-shaped prose
    under other names (``GUIDELINES``, ``RULES`` …) counts too; SQL, markup,
    error/help text and short strings do not.

    Ordinary code files (which have no such constants) produce nothing and
    stay a clean miss.
    """
    exclude = exclude or set()
    found: List[tuple] = []  # (lineno, name, value)
    for node in tree.body:
        if not (isinstance(node, (ast.Assign, ast.AnnAssign))):
            continue
        targets = node.targets if isinstance(node, ast.Assign) else [node.target]
        if len(targets) != 1 or not isinstance(targets[0], ast.Name):
            continue
        name = targets[0].id
        if name in exclude or node.value is None:
            continue
        value = _const_str(node.value)
        if value is None:
            continue
        text = value.strip()
        if _PROMPT_NAME.search(name):
            if len(text) >= _MIN_PROMPT_LEN:
                found.append((getattr(node, "lineno", 0), name, text))
        elif len(text) >= _MIN_PROMPT_LEN and _looks_like_prompt(name, text):
            found.append((getattr(node, "lineno", 0), name, text))

    if not found:
        return None

    found.sort(key=lambda t: t[0])
    # One constant: use it directly. Several: label and concatenate in source
    # order so a change to any one of them shows up in the diff.
    if len(found) == 1:
        prompt = found[0][2]
    else:
        prompt = "\n\n".join(f"# {name}\n{val}" for _, name, val in found)

    return BehavioralSnapshot(
        name=Path(source_file).stem or "prompt",
        system_prompt=prompt,
        source_framework="python-prompt-module",
        source_file=source_file,
        source_line=found[0][0],
        kind="prompt",
    )


# ── extraction ─────────────────────────────────────────────────────────────


def extract_snapshots(
    source: str,
    source_file: str = "<string>",
    framework: Optional[str] = None,
) -> List[BehavioralSnapshot]:
    """Extract every agent's behavioral surface from a source file.

    Args:
        source: file contents (Python, prompt file, template or config).
        source_file: path shown in metadata / errors; its extension picks the reader.
        framework: restrict to one adapter (e.g. "adk"); None tries all.

    Returns a list of snapshots, in source order. Empty if no agent found.
    """
    kind = _file_kind(source_file)
    if kind in ("markdown", "template"):
        return [_prompt_file_snapshot(source, source_file, kind)]
    if kind == "config":
        snap = _config_file_snapshot(source, source_file)
        return [snap] if snap is not None else []
    if kind == "other":
        return []

    # kind == "python"
    try:
        tree = ast.parse(source, filename=source_file)
    except SyntaxError:
        # Not valid Python (partial file, template, non-code) — never crash a scan.
        return []
    resolver = SymbolResolver(tree, source_file=source_file)
    _expand_star_kwargs(tree, resolver)
    adapters = get_adapters(framework)

    # Map each Call node to the variable it is assigned to (for naming).
    assigned = _assignment_targets(tree)

    found: List[Tuple[tuple, BehavioralSnapshot]] = []
    seen: set = set()
    for node in ast.walk(tree):
        if not isinstance(node, ast.Call):
            continue
        key = (getattr(node, "lineno", 0), getattr(node, "col_offset", 0))
        if key in seen:
            continue
        for adapter in adapters:
            try:
                if adapter.matches(node, resolver):
                    snap = adapter.extract(node, assigned.get(key), resolver)
                    if snap is not None:
                        for kw in node.keywords:
                            if kw.arg is None:  # **settings we couldn't expand
                                snap.mark_dynamic("kwargs", resolver.fingerprint([kw.value]),
                                                  short_source(kw.value, 60))
                        found.append((key, snap))
                        seen.add(key)
                        break  # first adapter to claim the call wins
            except Exception:
                # A malformed call must never crash a scan of a whole repo.
                continue

    # A call folded into another snapshot (a model object passed to an agent,
    # a SystemMessage inside a prompt template) is not its own surface.
    snapshots = [s for key, s in found if key not in resolver.consumed]

    if framework is None or not snapshots:
        # Prompt constants nobody consumed are still a surface (prompts.py).
        fallback = _python_prompt_module_snapshot(tree, source_file, exclude=resolver.used_names)
        if fallback is not None:
            snapshots.append(fallback)

    snapshots.sort(key=lambda s: s.source_line)
    return snapshots


def _expand_star_kwargs(tree: ast.Module, resolver: SymbolResolver) -> None:
    """Inline `f(**PARAMS)` when PARAMS is a dict literal (or `**{...}`).

    `client.chat.completions.create(**PARAMS, messages=m)` with
    `PARAMS = {"model": ..., "temperature": ...}` is common; without this
    the adapters see no model or temperature at all. Explicit keywords win
    over expanded ones, as in Python.
    """
    for node in ast.walk(tree):
        if not isinstance(node, ast.Call) or not any(k.arg is None for k in node.keywords):
            continue
        explicit = {k.arg for k in node.keywords if k.arg}
        new_keywords: List[ast.keyword] = []
        for kw in node.keywords:
            mapping = kw.value
            if kw.arg is None and isinstance(mapping, ast.Name):
                bound = resolver.binding(mapping)
                if isinstance(bound, ast.Dict):
                    resolver.used_names.add(mapping.id)
                    mapping = bound
            if kw.arg is None and isinstance(mapping, ast.Dict) and all(
                isinstance(k, ast.Constant) and isinstance(k.value, str) for k in mapping.keys
            ):
                for k, v in zip(mapping.keys, mapping.values):
                    if k.value not in explicit:
                        new_keywords.append(ast.keyword(arg=k.value, value=v))
                continue
            new_keywords.append(kw)
        node.keywords = new_keywords


def _primary(snaps: List[BehavioralSnapshot]) -> Optional[BehavioralSnapshot]:
    """The snapshot a single-agent caller means: the first agent, else the first."""
    for s in snaps:
        if s.kind == "agent":
            return s
    return snaps[0] if snaps else None


def _select(snaps: List[BehavioralSnapshot], agent: Optional[str]) -> List[BehavioralSnapshot]:
    if agent is None:
        return snaps
    return [s for s in snaps if agent in (s.name, s.agent_symbol)]


def extract_snapshot(
    source: str,
    source_file: str = "<string>",
    framework: Optional[str] = None,
    agent: Optional[str] = None,
) -> Optional[BehavioralSnapshot]:
    """Extract a single agent snapshot.

    If `agent` is given, return the snapshot whose name or symbol matches;
    otherwise return the first agent found (the common single-agent case).
    """
    snaps = extract_snapshots(source, source_file, framework)
    if not snaps:
        return None
    if agent is None:
        return _primary(snaps)
    for s in snaps:
        if agent in (s.name, s.agent_symbol):
            return s
    return None


def extract_from_file(
    path: str | Path,
    framework: Optional[str] = None,
    agent: Optional[str] = None,
) -> Optional[BehavioralSnapshot]:
    p = Path(path)
    return extract_snapshot(
        p.read_text(encoding="utf-8"),
        source_file=str(p),
        framework=framework,
        agent=agent,
    )


# ── diffing ────────────────────────────────────────────────────────────────


def _pair_snapshots(
    old: List[BehavioralSnapshot], new: List[BehavioralSnapshot]
) -> List[Tuple[Optional[BehavioralSnapshot], Optional[BehavioralSnapshot]]]:
    """Match each surface across versions: by name, then symbol, then order.

    Renaming the Python variable an agent is bound to (or the name of a
    model object) must not read as "agent removed + agent added".
    """
    o_left = list(range(len(old)))
    n_left = list(range(len(new)))
    matched: List[Tuple[int, int]] = []
    keyfns = (
        lambda s: (s.source_framework, s.kind, s.name),
        lambda s: (s.source_framework, s.kind, s.agent_symbol) if s.agent_symbol else None,
        lambda s: (s.source_framework, s.kind),
    )
    for keyfn in keyfns:
        bo: Dict[Any, List[int]] = defaultdict(list)
        bn: Dict[Any, List[int]] = defaultdict(list)
        for i in o_left:
            k = keyfn(old[i])
            if k is not None:
                bo[k].append(i)
        for i in n_left:
            k = keyfn(new[i])
            if k is not None:
                bn[k].append(i)
        for k, ois in bo.items():
            for oi, ni in zip(ois, bn.get(k, [])):
                matched.append((oi, ni))
                o_left.remove(oi)
                n_left.remove(ni)
    pairs: List[Tuple[Optional[BehavioralSnapshot], Optional[BehavioralSnapshot]]] = (
        [(old[o], new[n]) for o, n in matched]
        + [(old[o], None) for o in o_left]
        + [(None, new[n]) for n in n_left]
    )
    pairs.sort(key=lambda p: (p[1] or p[0]).source_line)  # type: ignore[union-attr]
    return pairs


def _presence_report(old: Optional[BehavioralSnapshot], new: Optional[BehavioralSnapshot]):
    """An agent/task that exists in only one version of a multi-surface file."""
    from ctxwitch.core.dimensions import BehavioralReport, Dimension, DimensionImpact, Severity

    snap = new or old
    what = {"task": "Task", "crew": "Crew"}.get(snap.kind, "Agent")
    if new is not None:
        sev = Severity.SIGNIFICANT if snap.kind == "task" else Severity.MINOR
        reason = f"{what} '{snap.name}' added in this file."
        old_sig, new_sig = "(none)", snap.name
    else:
        sev = Severity.SIGNIFICANT
        reason = f"{what} '{snap.name}' removed from this file."
        old_sig, new_sig = snap.name, "(removed)"
    impacts = [
        DimensionImpact(dimension=d, severity=sev, reason=reason, old_signal=old_sig,
                        new_signal=new_sig)
        if d == Dimension.TASK_SCOPE else
        DimensionImpact(dimension=d, severity=Severity.NO_CHANGE, reason="No change detected")
        for d in Dimension
    ]
    report = BehavioralReport(impacts=impacts)
    report.compute_compound_severity()
    report.details = [f"[{sev.label}] Task Scope: {reason}"]
    return report


def _merge_reports(parts):
    """One report from several (label, report, unresolved) parts."""
    from ctxwitch.core.dimensions import BehavioralReport, Dimension, DimensionImpact, Severity

    by_dim: Dict[Any, List[DimensionImpact]] = defaultdict(list)
    details: List[str] = []
    for label, rep, _ in parts:
        for imp in rep.impacts:
            if imp.severity == Severity.NO_CHANGE:
                continue
            by_dim[imp.dimension].append(DimensionImpact(
                dimension=imp.dimension, severity=imp.severity,
                reason=f"[{label}] {imp.reason}", old_signal=imp.old_signal,
                new_signal=imp.new_signal, confidence=imp.confidence,
            ))
        details.extend(f"[{label}] {d}" for d in rep.details)
    final: List[DimensionImpact] = []
    for dim in Dimension:
        group = by_dim.get(dim)
        if not group:
            final.append(DimensionImpact(dimension=dim, severity=Severity.NO_CHANGE,
                                         reason="No change detected"))
            continue
        group.sort(key=lambda i: i.severity, reverse=True)
        best = group[0]
        extra = [g.reason for g in group[1:] if g.severity >= Severity.MINOR and g.reason != best.reason]
        if extra:
            best = DimensionImpact(dimension=best.dimension, severity=best.severity,
                                   reason=best.reason + "; " + "; ".join(extra[:2]),
                                   old_signal=best.old_signal, new_signal=best.new_signal,
                                   confidence=best.confidence)
        final.append(best)
    report = BehavioralReport(impacts=final)
    report.compute_compound_severity()
    report.details = details
    unresolved = []
    for label, _, items in parts:
        for u in items:
            u.agent = label
            unresolved.append(u)
    if unresolved:
        report.attach_unresolved(unresolved)
    return report


def diff_code(
    old_source: str,
    new_source: str,
    source_file: str = "<string>",
    framework: Optional[str] = None,
    agent: Optional[str] = None,
    use_judge: bool = False,
):
    """Run CBIA between two source versions of the same agent file.

    Returns a (BehavioralReport, old_snapshot, new_snapshot) tuple. Either
    snapshot may be None if the agent could not be found in that version
    (e.g. it was just added or removed). When the file holds several
    surfaces, every one of them is diffed and the reports are merged; the
    returned snapshots are the primary (first) agent of each version.

    Changed fields that could not be read statically are listed in
    `report.unresolved` (`report.unreadable` is True); they never change
    `report.compound_severity`.
    """
    from ctxwitch.core.behavioral import analyze_behavioral_impact
    from ctxwitch.extract.unresolved import find_unresolved

    old_snaps = _select(extract_snapshots(old_source, source_file, framework), agent)
    new_snaps = _select(extract_snapshots(new_source, source_file, framework), agent)
    old_primary, new_primary = _primary(old_snaps), _primary(new_snaps)

    pairs = _pair_snapshots(old_snaps, new_snaps)
    if not pairs:
        return analyze_behavioral_impact({}, {}, use_judge=use_judge), None, None

    multi = len(pairs) > 1
    parts = []
    for o, n in pairs:
        if o is not None and n is not None:
            rep = analyze_behavioral_impact(o.to_context_dict(), n.to_context_dict(),
                                            use_judge=use_judge)
        elif multi and (o or n).kind in ("agent", "task", "crew") and old_snaps and new_snaps:
            rep = _presence_report(o, n)
        elif multi and old_snaps and new_snaps:
            # a model / prompt / run surface appearing or disappearing: diff it
            # against an empty surface of the same kind
            snap = o or n
            empty = BehavioralSnapshot(name=snap.name, kind=snap.kind,
                                       source_framework=snap.source_framework).to_context_dict()
            old_d = o.to_context_dict() if o else empty
            new_d = n.to_context_dict() if n else empty
            rep = analyze_behavioral_impact(old_d, new_d, use_judge=use_judge)
        else:
            old_d = o.to_context_dict() if o else {}
            new_d = n.to_context_dict() if n else {}
            rep = analyze_behavioral_impact(old_d, new_d, use_judge=use_judge)
        parts.append(((n or o).name, rep, find_unresolved(o, n)))

    active = [p for p in parts if p[1].changed_dimensions or p[2]]
    if len(active) <= 1:
        label, report, unresolved = active[0] if active else parts[0]
        if unresolved:
            report.attach_unresolved(unresolved)
    else:
        report = _merge_reports(active)
    return report, old_primary, new_primary


def _assignment_targets(tree: ast.Module) -> Dict[tuple, str]:
    """Map (lineno, col) of a Call value node -> the name it's assigned to."""
    out: Dict[tuple, str] = {}
    for node in ast.walk(tree):
        target_name: Optional[str] = None
        value: Optional[ast.AST] = None
        if isinstance(node, ast.Assign) and isinstance(node.value, ast.Call):
            value = node.value
            if node.targets and isinstance(node.targets[0], ast.Name):
                target_name = node.targets[0].id
        elif isinstance(node, ast.AnnAssign) and isinstance(node.value, ast.Call):
            value = node.value
            if isinstance(node.target, ast.Name):
                target_name = node.target.id
        if value is not None and target_name is not None:
            out[(value.lineno, value.col_offset)] = target_name
    return out
