"""Static resolution helpers for the code extractor.

Real agent code rarely inlines everything into the constructor call:

    SUPPORT_PROMPT = "You are Aria...\\nEscalate refunds over $100."
    root_agent = LlmAgent(instruction=SUPPORT_PROMPT, model="gemini-2.0-flash")

To produce a strong snapshot the extractor has to follow that reference back
to its string value, concatenate `"a" + "b"` and implicitly-joined string
literals, evaluate simple literals (numbers, bools, lists), and pull a tool's
description from the docstring of the function it points at — all without
executing the module. `SymbolResolver` walks the module AST once and answers
those questions for the adapters.

It also answers two questions v0.4 needs for honest "couldn't read" reports:

* `resolve_template` reads the static text of prompts that are only partly
  static (f-strings, ``.format()``, ``dedent(...)``), keeping runtime parts as
  ``{placeholders}`` and returning the runtime expressions separately;
* `fingerprint` / `function_fingerprint` give a formatting-, comment-,
  logging- and local-rename-insensitive identity for an unresolvable
  expression or a function body, so "this dynamic value changed" can be told
  apart from "this dynamic value is the same as before".
"""

from __future__ import annotations

import ast
import hashlib
import inspect
import textwrap
from dataclasses import dataclass, field
from typing import Any, Dict, List, Optional, Set, Tuple

# Sentinel: "the extractor could not statically resolve this value."
UNRESOLVED = object()

# Calls that only log / print — dropped when fingerprinting a function body,
# so adding a log line to a tool is not reported as a behavior change.
_LOG_METHODS = {"debug", "info", "warning", "warn", "error", "exception",
                "critical", "fatal", "log", "trace", "success"}
_LOG_HEADS = {"logger", "logging", "log", "_logger", "_log", "LOGGER", "LOG",
              "logfire", "structlog", "loguru"}


@dataclass
class Template:
    """Static reading of a (possibly partly dynamic) string expression."""

    text: str = ""
    readable: bool = False             # some static text was recovered
    static: bool = False               # fully static: no runtime parts at all
    dynamic: List[ast.AST] = field(default_factory=list)  # runtime sub-expressions


class SymbolResolver:
    """A one-file static symbol table over a parsed module.

    Collects module-level (and class-level) constant assignments and function
    definitions, then resolves AST value nodes against them. Deliberately
    conservative: anything it cannot prove it returns as UNRESOLVED, and the
    caller records the field name in `dynamic_fields` rather than guessing.
    """

    def __init__(self, module: ast.Module, source_file: str = ""):
        self.module = module
        self.source_file = source_file
        self.constants: Dict[str, ast.AST] = {}
        self.functions: Dict[str, ast.FunctionDef] = {}
        self.classes: Dict[str, ast.ClassDef] = {}
        self.imports: Dict[str, str] = {}      # local name -> dotted origin
        self.module_names: List[str] = []      # top-level assignment targets, in order
        self.used_names: Set[str] = set()      # constants read by some adapter
        self.consumed: Set[Tuple[int, int]] = set()  # calls folded into another snapshot
        self._fn_fp_cache: Dict[str, str] = {}
        self._enclosing: Optional[Dict[int, ast.AST]] = None
        self._index(module)

    def _index(self, module: ast.Module) -> None:
        for node in module.body:
            if isinstance(node, ast.Assign):
                for target in node.targets:
                    if isinstance(target, ast.Name):
                        self.module_names.append(target.id)
            elif isinstance(node, ast.AnnAssign) and isinstance(node.target, ast.Name):
                self.module_names.append(node.target.id)
        for node in ast.walk(module):
            if isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef)):
                self.functions.setdefault(node.name, node)
            elif isinstance(node, ast.ClassDef):
                self.classes.setdefault(node.name, node)
            elif isinstance(node, ast.Assign):
                # NAME = <value>   (only simple, single-target name bindings)
                for target in node.targets:
                    if isinstance(target, ast.Name):
                        self.constants.setdefault(target.id, node.value)
            elif isinstance(node, ast.AnnAssign) and node.value is not None:
                if isinstance(node.target, ast.Name):
                    self.constants.setdefault(node.target.id, node.value)
            elif isinstance(node, ast.Import):
                for alias in node.names:
                    local = alias.asname or alias.name.split(".")[0]
                    self.imports.setdefault(local, alias.name if alias.asname else local)
            elif isinstance(node, ast.ImportFrom):
                mod = "." * (node.level or 0) + (node.module or "")
                for alias in node.names:
                    if alias.name == "*":
                        continue
                    self.imports.setdefault(alias.asname or alias.name, f"{mod}.{alias.name}")

    # ── scopes ──────────────────────────────────────────────────────────

    def enclosing_function(self, node: ast.AST) -> Optional[ast.AST]:
        """Innermost function definition containing `node` (None at module level)."""
        if self._enclosing is None:
            self._enclosing = {}

            def visit(n: ast.AST, fn: Optional[ast.AST]) -> None:
                for child in ast.iter_child_nodes(n):
                    inner = child if isinstance(child, (ast.FunctionDef, ast.AsyncFunctionDef,
                                                        ast.Lambda)) else fn
                    if fn is not None:
                        self._enclosing[id(child)] = fn
                    visit(child, inner)

            visit(self.module, None)
        return self._enclosing.get(id(node))

    def local_index(self, node: ast.AST) -> Optional[int]:
        """Position of a NAME among its enclosing function's locals/parameters.

        Lets fingerprints and placeholders identify a local by *slot* instead
        of spelling, so renaming a parameter is not a change.
        """
        if not isinstance(node, ast.Name):
            return None
        fn = self.enclosing_function(node)
        if fn is None or isinstance(fn, ast.Lambda):
            return None
        names = _ordered_locals(fn)
        return names.index(node.id) if node.id in names else None

    def placeholder(self, node: ast.AST) -> str:
        """`{expr}` text for a runtime part; `{…}` for a plain local name."""
        if self.local_index(node) is not None:
            return "{…}"
        return "{" + _unparse(node) + "}"

    # ── names / imports ─────────────────────────────────────────────────

    def qualname(self, node: ast.AST) -> Optional[str]:
        """Dotted name of `node` with its head expanded through imports.

        `Agent` after `from agents import Agent` -> "agents.Agent";
        `adk.Agent` after `from google import adk` -> "google.adk.Agent".
        Returns the plain dotted name when the head isn't imported.
        """
        dotted = _dotted_name(node)
        if dotted is None:
            return None
        head, _, rest = dotted.partition(".")
        origin = self.imports.get(head)
        if origin is None:
            return dotted
        return f"{origin}.{rest}" if rest else origin

    def is_imported(self, name: str) -> bool:
        return name in self.imports

    def binding(self, node: ast.AST) -> Optional[ast.AST]:
        """The value bound to a NAME (`x = <value>`), if the module has one."""
        if isinstance(node, ast.Name) and node.id in self.constants:
            return self.constants[node.id]
        return None

    def consume(self, call: ast.AST) -> None:
        """Mark a Call as folded into another snapshot (not its own agent)."""
        if isinstance(call, ast.Call):
            self.consumed.add((getattr(call, "lineno", 0), getattr(call, "col_offset", 0)))

    # ── value resolution ────────────────────────────────────────────────

    def resolve(self, node: Optional[ast.AST], _depth: int = 0) -> Any:
        """Resolve an AST value node to a Python value, or UNRESOLVED.

        Handles: str/num/bool/None constants, implicitly-joined and
        `+`-concatenated strings, lists/tuples of resolvable items, dict
        literals with constant keys, and NAME references to module constants
        (followed recursively, with a depth guard against cycles).
        """
        if node is None or _depth > 12:
            return UNRESOLVED

        # Literal constant: "...", 0.8, True, None
        if isinstance(node, ast.Constant):
            return node.value

        # Unary minus on a number: -1, -0.5
        if isinstance(node, ast.UnaryOp) and isinstance(node.op, (ast.USub, ast.UAdd)):
            val = self.resolve(node.operand, _depth + 1)
            if isinstance(val, (int, float)) and not isinstance(val, bool):
                return -val if isinstance(node.op, ast.USub) else val
            return UNRESOLVED

        # f-string: keep the literal parts, mark the whole thing dynamic by
        # returning UNRESOLVED unless every piece is a plain constant.
        if isinstance(node, ast.JoinedStr):
            parts: List[str] = []
            for value in node.values:
                if isinstance(value, ast.Constant) and isinstance(value.value, str):
                    parts.append(value.value)
                else:
                    return UNRESOLVED  # runtime interpolation -> not static
            return "".join(parts)

        # String / numeric concatenation: a + b, a * n
        if isinstance(node, ast.BinOp):
            left = self.resolve(node.left, _depth + 1)
            right = self.resolve(node.right, _depth + 1)
            if left is UNRESOLVED or right is UNRESOLVED:
                return UNRESOLVED
            if _contains_unresolved(left) or _contains_unresolved(right):
                return UNRESOLVED
            try:
                if isinstance(node.op, ast.Add):
                    return left + right
                if isinstance(node.op, ast.Mult):
                    return left * right
            except TypeError:
                return UNRESOLVED
            return UNRESOLVED

        # Collections
        if isinstance(node, (ast.List, ast.Tuple, ast.Set)):
            out = []
            for elt in node.elts:
                if isinstance(elt, ast.Starred):
                    out.append(UNRESOLVED)
                    continue
                val = self.resolve(elt, _depth + 1)
                # keep a placeholder so length/among-known items still read
                out.append(UNRESOLVED if val is UNRESOLVED else val)
            return out

        if isinstance(node, ast.Dict):
            out_d: Dict[Any, Any] = {}
            for k, v in zip(node.keys, node.values):
                key = self.resolve(k, _depth + 1) if k is not None else UNRESOLVED
                val = self.resolve(v, _depth + 1)
                if key is UNRESOLVED:
                    return UNRESOLVED
                out_d[key] = val
            return out_d

        # NAME -> follow to its module-level binding
        if isinstance(node, ast.Name):
            if node.id in self.constants:
                val = self.resolve(self.constants[node.id], _depth + 1)
                if val is not UNRESOLVED:
                    self.used_names.add(node.id)
                return val
            return UNRESOLVED

        # dict(...) with keyword args: dict(type="enabled", budget_tokens=10)
        if isinstance(node, ast.Call) and _dotted_name(node.func) == "dict" and not node.args:
            out_k: Dict[str, Any] = {}
            for kw in node.keywords:
                if kw.arg is None:
                    return UNRESOLVED
                out_k[kw.arg] = self.resolve(kw.value, _depth + 1)
            return out_k

        # Pure string transforms on a resolvable value: dedent(X), X.strip()
        if isinstance(node, ast.Call):
            tmpl = self.resolve_template(node, _depth + 1)
            if tmpl.static:
                return tmpl.text

        # Attribute like some_enum.VALUE or module.CONST — a symbol we can't
        # see the value of.
        return UNRESOLVED

    def resolve_str(self, node: Optional[ast.AST]) -> Tuple[Optional[str], bool]:
        """Resolve to a string. Returns (value, ok). ok=False -> dynamic."""
        val = self.resolve(node)
        if isinstance(val, str):
            return val, True
        return None, False

    def resolve_template(self, node: Optional[ast.AST], _depth: int = 0) -> Template:
        """Read the static text of a string expression, keeping runtime parts.

        `f"You help {user}. Never share balances."` reads as
        "You help {user}. Never share balances." with `user` as a dynamic
        part. A call we can't evaluate (`load_prompt("x")`) is not readable.
        """
        if node is None or _depth > 12:
            return Template()

        if isinstance(node, ast.Constant):
            if isinstance(node.value, str):
                return Template(node.value, True, True)
            return Template()

        if isinstance(node, ast.JoinedStr):
            text, dyn, static = [], [], True
            for value in node.values:
                if isinstance(value, ast.Constant) and isinstance(value.value, str):
                    text.append(value.value)
                elif isinstance(value, ast.FormattedValue):
                    # Interpolations are runtime values: keep them as
                    # placeholders (their identity goes into the fingerprint).
                    text.append(self.placeholder(value.value))
                    dyn.append(value.value)
                    static = False
            joined = "".join(text)
            return Template(joined, bool(joined.strip()), static, dyn)

        if isinstance(node, ast.BinOp) and isinstance(node.op, ast.Add):
            left = self.resolve_template(node.left, _depth + 1)
            right = self.resolve_template(node.right, _depth + 1)
            if not (left.readable or right.readable):
                return Template(dynamic=[node])
            parts = []
            dyn: List[ast.AST] = []
            for side, sub in ((left, node.left), (right, node.right)):
                if side.readable:
                    parts.append(side.text)
                    dyn.extend(side.dynamic)
                else:
                    parts.append(self.placeholder(sub))
                    dyn.append(sub)
            return Template("".join(parts), True, left.static and right.static, dyn)

        if isinstance(node, ast.BinOp) and isinstance(node.op, ast.Mod):
            base = self.resolve_template(node.left, _depth + 1)
            if base.readable:
                val = self.resolve(node.right, _depth + 1)
                if base.static and not _contains_unresolved(val) and val is not UNRESOLVED:
                    try:
                        return Template(base.text % (tuple(val) if isinstance(val, list) else val),
                                        True, True)
                    except Exception:
                        pass
                return Template(base.text, True, False, base.dynamic + [node.right])
            return Template(dynamic=[node])

        if isinstance(node, ast.Name):
            bound = self.constants.get(node.id)
            if bound is not None:
                tmpl = self.resolve_template(bound, _depth + 1)
                if tmpl.readable:
                    self.used_names.add(node.id)
                    return tmpl
            return Template(dynamic=[node])

        if isinstance(node, ast.Call):
            return self._template_call(node, _depth)

        return Template(dynamic=[node])

    def _template_call(self, node: ast.Call, _depth: int) -> Template:
        func = node.func
        fname = _dotted_name(func) or ""
        tail = fname.split(".")[-1]

        # dedent(X) / textwrap.dedent(X) / inspect.cleandoc(X)
        if tail in {"dedent", "cleandoc"} and len(node.args) == 1:
            inner = self.resolve_template(node.args[0], _depth + 1)
            if inner.readable:
                fn = textwrap.dedent if tail == "dedent" else inspect.cleandoc
                return Template(fn(inner.text), True, inner.static, inner.dynamic)
            return Template(dynamic=[node])

        if isinstance(func, ast.Attribute):
            # X.strip() / X.lstrip() / X.rstrip()
            if func.attr in {"strip", "lstrip", "rstrip"} and not node.args:
                inner = self.resolve_template(func.value, _depth + 1)
                if inner.readable:
                    return Template(getattr(inner.text, func.attr)(), True,
                                    inner.static, inner.dynamic)
                return Template(dynamic=[node])

            # "sep".join([...])
            if func.attr == "join" and len(node.args) == 1:
                sep = self.resolve(func.value, _depth + 1)
                seq = node.args[0]
                if isinstance(sep, str) and isinstance(seq, ast.Name):
                    seq = self.constants.get(seq.id, seq)
                if isinstance(sep, str) and isinstance(seq, (ast.List, ast.Tuple)):
                    parts = [self.resolve_template(e, _depth + 1) for e in seq.elts]
                    if all(p.readable for p in parts):
                        dyn = [d for p in parts for d in p.dynamic]
                        return Template(sep.join(p.text for p in parts), True,
                                        all(p.static for p in parts), dyn)
                return Template(dynamic=[node])

            # TEMPLATE.format(name=value, ...)
            if func.attr == "format":
                base = self.resolve_template(func.value, _depth + 1)
                if not base.readable:
                    return Template(dynamic=[node])
                text, dyn, static = base.text, list(base.dynamic), base.static
                for kw in node.keywords:
                    if kw.arg is None:
                        dyn.append(kw.value)
                        static = False
                        continue
                    if isinstance(kw.value, ast.Constant) and isinstance(
                        kw.value.value, (str, int, float)
                    ) and not isinstance(kw.value.value, bool):
                        text = text.replace("{" + kw.arg + "}", str(kw.value.value))
                    else:
                        dyn.append(kw.value)
                        static = False
                if node.args:
                    dyn.extend(node.args)
                    static = False
                return Template(text, True, static, dyn)

        return Template(dynamic=[node])

    # ── fingerprints (identity of what we can't read) ───────────────────

    def fingerprint(self, nodes: List[ast.AST]) -> str:
        """Stable identity of unresolvable expressions, for change detection.

        Formatting- and comment-insensitive (AST based). Includes what the
        expression refers to inside this file — the body of a local function
        it calls, the value of a local name it reads, the import a name comes
        from — so `build_prompt()` with a changed `build_prompt` body counts
        as changed even though the call site is identical.
        """
        import copy

        parts: List[str] = []
        for node in nodes:
            fn = self.enclosing_function(node)
            local_names = _ordered_locals(fn) if fn is not None and not isinstance(fn, ast.Lambda) else []
            norm = _Normalizer(local_names).visit(copy.deepcopy(node))
            parts.append(_dump(norm))
            refs: Set[str] = set()
            for sub in ast.walk(node):
                if isinstance(sub, ast.Name):
                    refs.add(sub.id)
            for ref in sorted(refs):
                if ref in local_names:
                    if ref in self.constants:
                        slot = local_names.index(ref)
                        parts.append(f"local:{slot}={_dump(self.constants[ref])}")
                elif ref in self.functions:
                    parts.append(f"fn:{ref}={self.function_fingerprint(ref)}")
                elif ref in self.imports:
                    parts.append(f"import:{ref}={self.imports[ref]}")
                elif ref in self.constants:
                    parts.append(f"name:{ref}={_dump(self.constants[ref])}")
        return _hash("\n".join(parts))

    def function_fingerprint(self, name: str, _seen: Optional[Set[str]] = None) -> str:
        """Identity of a function's *behavior-bearing* body.

        Ignores the docstring (read separately as the tool description),
        comments, formatting, logging/print calls, no-op string statements,
        decorators, annotations and the names of locals/parameters. Includes
        the fingerprints of same-module functions it calls (depth-limited), so
        a change in a helper used by a tool is a change to that tool.
        """
        if _seen is None and name in self._fn_fp_cache:
            return self._fn_fp_cache[name]
        fn = self.functions.get(name)
        if fn is None:
            return ""
        seen = set(_seen or ())
        seen.add(name)
        # Same-module functions this one references are identified by their
        # own (content) fingerprint, not their name: renaming a helper is not
        # a change, editing it is.
        alias: Dict[str, str] = {}
        for sub in ast.walk(fn):
            if isinstance(sub, ast.Name) and sub.id in self.functions and sub.id != name:
                if sub.id in seen or len(seen) > 4:
                    alias[sub.id] = "fn_rec"
                else:
                    alias[sub.id] = "fn_" + self.function_fingerprint(sub.id, seen)
        fp = _hash(_normalized_body(fn, alias))
        if _seen is None:
            self._fn_fp_cache[name] = fp
        return fp

    def function_signature(self, name: str) -> Dict[str, Any]:
        """A tool function's parameter schema: names, annotations, defaults.

        Context parameters injected by frameworks (self, ctx, RunContext …)
        are left out — the model never sees them.
        """
        fn = self.functions.get(name)
        if fn is None:
            return {}
        args = fn.args
        positional = list(args.posonlyargs) + list(args.args)
        defaults = [None] * (len(positional) - len(args.defaults)) + list(args.defaults)
        params: Dict[str, str] = {}
        for arg, default in zip(positional, defaults):
            if _is_context_param(arg):
                continue
            ann = _unparse(arg.annotation) if arg.annotation is not None else ""
            params[arg.arg] = ann + (f" = {_unparse(default)}" if default is not None else "")
        for arg, default in zip(args.kwonlyargs, args.kw_defaults):
            if _is_context_param(arg):
                continue
            ann = _unparse(arg.annotation) if arg.annotation is not None else ""
            params[arg.arg] = ann + (f" = {_unparse(default)}" if default is not None else "")
        return params

    def single_return(self, name: str) -> Optional[ast.AST]:
        """The returned expression if the function body is just `return <expr>`."""
        fn = self.functions.get(name)
        if fn is None:
            return None
        stmts = [s for s in fn.body if not _is_docstring_stmt(s)]
        if len(stmts) == 1 and isinstance(stmts[0], ast.Return):
            return stmts[0].value
        return None

    # ── tool / callable resolution ──────────────────────────────────────

    def function_docstring(self, name: str) -> str:
        fn = self.functions.get(name)
        if fn is None:
            return ""
        return (ast.get_docstring(fn) or "").strip()

    def has_function(self, name: str) -> bool:
        return name in self.functions

    def decorated_with(self, fn: ast.AST) -> List[str]:
        """Dotted names of a function's decorators (calls reduced to callee)."""
        out = []
        for dec in getattr(fn, "decorator_list", []):
            target = dec.func if isinstance(dec, ast.Call) else dec
            name = _dotted_name(target)
            if name:
                out.append(name)
        return out


def get_kwarg(call: ast.Call, name: str) -> Optional[ast.AST]:
    """Return the AST value node for keyword `name`, if present."""
    for kw in call.keywords:
        if kw.arg == name:
            return kw.value
    return None


def get_arg(call: ast.Call, index: int, name: Optional[str] = None) -> Optional[ast.AST]:
    """Keyword `name` if given, else positional argument `index`."""
    if name is not None:
        val = get_kwarg(call, name)
        if val is not None:
            return val
    if 0 <= index < len(call.args) and not isinstance(call.args[index], ast.Starred):
        return call.args[index]
    return None


def call_name(call: ast.Call) -> Optional[str]:
    """The (possibly dotted) name of the thing being called.

    LlmAgent(...) -> "LlmAgent"; adk.Agent(...) -> "adk.Agent";
    client.messages.create(...) -> "client.messages.create".
    """
    return _dotted_name(call.func)


def _dotted_name(node: ast.AST) -> Optional[str]:
    if isinstance(node, ast.Name):
        return node.id
    if isinstance(node, ast.Attribute):
        base = _dotted_name(node.value)
        return f"{base}.{node.attr}" if base else node.attr
    if isinstance(node, ast.Call):
        # chained call: client.beta.chat.completions.parse(...).x -> keep tail
        return _dotted_name(node.func)
    if isinstance(node, ast.Subscript):
        # generic constructor: Agent[UserContext](...) -> "Agent"
        return _dotted_name(node.value)
    return None


def first_line(node: ast.AST) -> int:
    return getattr(node, "lineno", 0) or 0


def short_source(node: Optional[ast.AST], limit: int = 80) -> str:
    """Compact one-line source for an expression, for human-readable reasons."""
    if node is None:
        return ""
    text = " ".join(_unparse(node).split())
    return text if len(text) <= limit else text[: limit - 1] + "…"


# ── internals ───────────────────────────────────────────────────────────────


def _unparse(node: ast.AST) -> str:
    try:
        return ast.unparse(node)
    except Exception:  # pragma: no cover - malformed synthetic nodes
        return "?"


def _dump(node: ast.AST) -> str:
    return ast.dump(node, annotate_fields=False, include_attributes=False)


def _hash(text: str) -> str:
    return hashlib.sha1(text.encode("utf-8")).hexdigest()[:16]


def _contains_unresolved(val: Any) -> bool:
    if val is UNRESOLVED:
        return True
    if isinstance(val, list):
        return any(_contains_unresolved(v) for v in val)
    if isinstance(val, dict):
        return any(_contains_unresolved(v) for v in val.values())
    return False


def _is_docstring_stmt(stmt: ast.AST) -> bool:
    return (isinstance(stmt, ast.Expr) and isinstance(stmt.value, ast.Constant)
            and isinstance(stmt.value.value, str))


def _is_log_stmt(stmt: ast.AST) -> bool:
    if not (isinstance(stmt, ast.Expr) and isinstance(stmt.value, ast.Call)):
        return False
    name = _dotted_name(stmt.value.func) or ""
    if name in {"print", "pprint", "pp", "console.print", "console.log"}:
        return True
    parts = name.split(".")
    if len(parts) >= 2 and parts[-1] in _LOG_METHODS:
        owner = parts[-2]
        return owner in _LOG_HEADS or "log" in owner.lower()
    return False


_CONTEXT_PARAM_NAMES = {"self", "cls", "ctx", "context", "tool_context", "run_context",
                        "wrapper", "config", "callback_context", "runtime"}
_CONTEXT_ANNOTATIONS = ("RunContext", "RunContextWrapper", "ToolContext", "InjectedState",
                        "InjectedToolArg", "InjectedStore", "CallbackContext",
                        "ToolRuntime", "RunnableConfig", "CancellationToken")


def _is_context_param(arg: ast.arg) -> bool:
    if arg.arg in _CONTEXT_PARAM_NAMES:
        return True
    ann = _unparse(arg.annotation) if arg.annotation is not None else ""
    return any(a in ann for a in _CONTEXT_ANNOTATIONS)


class _Normalizer(ast.NodeTransformer):
    """Drop docstrings/logging and rename locals to positional placeholders."""

    def __init__(self, local_names: List[str], alias: Optional[Dict[str, str]] = None):
        self.mapping = dict(alias or {})
        self.mapping.update({n: f"_v{i}" for i, n in enumerate(local_names)})

    def visit_Name(self, node: ast.Name) -> ast.AST:
        if node.id in self.mapping:
            return ast.copy_location(ast.Name(id=self.mapping[node.id], ctx=node.ctx), node)
        return node

    def visit_arg(self, node: ast.arg) -> ast.AST:
        new = ast.arg(arg=self.mapping.get(node.arg, node.arg), annotation=None)
        return ast.copy_location(new, node)

    def _clean_body(self, body: List[ast.stmt]) -> List[ast.stmt]:
        out = []
        for stmt in body:
            if _is_docstring_stmt(stmt) or _is_log_stmt(stmt):
                continue
            out.append(self.visit(stmt))
        return out or [ast.Pass()]

    def generic_visit(self, node: ast.AST) -> ast.AST:
        for fname, value in ast.iter_fields(node):
            if isinstance(value, list) and value and all(isinstance(v, ast.stmt) for v in value):
                setattr(node, fname, self._clean_body(value))
            elif isinstance(value, list):
                new_list = []
                for item in value:
                    if isinstance(item, ast.AST):
                        item = self.visit(item)
                        if item is None:
                            continue
                    new_list.append(item)
                setattr(node, fname, new_list)
            elif isinstance(value, ast.AST):
                setattr(node, fname, self.visit(value))
        return node


def _ordered_locals(fn: ast.AST) -> List[str]:
    """Parameters then assigned names of a function, in first-seen order."""
    args = fn.args  # type: ignore[attr-defined]
    names: List[str] = []
    for arg in list(args.posonlyargs) + list(args.args) + list(args.kwonlyargs):
        names.append(arg.arg)
    if args.vararg:
        names.append(args.vararg.arg)
    if args.kwarg:
        names.append(args.kwarg.arg)
    declared_global: Set[str] = set()
    for sub in ast.walk(fn):
        if isinstance(sub, (ast.Global, ast.Nonlocal)):
            declared_global.update(sub.names)
    for sub in ast.walk(fn):
        if isinstance(sub, ast.Name) and isinstance(sub.ctx, ast.Store):
            if sub.id not in names and sub.id not in declared_global:
                names.append(sub.id)
        elif isinstance(sub, ast.arg) and sub.arg not in names:
            names.append(sub.arg)
    return names


def _normalized_body(fn: ast.AST, alias: Optional[Dict[str, str]] = None) -> str:
    import copy

    fn = copy.deepcopy(fn)
    norm = _Normalizer(_ordered_locals(fn), alias)
    body = norm._clean_body(fn.body)  # type: ignore[attr-defined]
    return "\n".join(_dump(stmt) for stmt in body)
