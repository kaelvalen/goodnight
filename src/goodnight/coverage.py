"""Which lines of the user's own files ran, and the step-gated branches among those that never did."""

import ast
import os
import sys
import threading

from .thresholds import COVERAGE_CAP, COVERAGE_MIN_HITS

_OURS = os.path.dirname(os.path.abspath(__file__)) + os.sep
# the interpreter's own files (a uv, pyenv or conda Python lives under the home directory)
_PYTHON = sorted({os.path.abspath(p) + os.sep for p in (sys.prefix, sys.base_prefix, sys.exec_prefix,
                                                        sys.base_exec_prefix) if p and os.path.abspath(p) != os.sep})
_TRIVIAL = (ast.Raise, ast.Break, ast.Continue, ast.Return, ast.Pass)


class LineCounter:
    """Counts line executions in files under `roots` (not installed packages, not goodnight)."""

    def __init__(self, roots: list[str], backend: str | None = None):
        self.roots = [os.path.abspath(r) + os.sep for r in roots]
        # an interpreter prefix that holds a root (Python installed with --prefix=$HOME) is not excluded
        self.python = [p for p in _PYTHON if not any(r.startswith(p) for r in self.roots)]
        self.backend = backend or ("monitoring" if hasattr(sys, "monitoring") else "settrace")
        self.unavailable = False  # every sys.monitoring tool id was taken
        self.counts: dict[str, dict[int, int]] = {}
        self._user: dict[str, bool] = {}
        self._tool: int | None = None
        self._on = False

    def _is_user(self, filename: str) -> bool:
        known = self._user.get(filename)
        if known is None:
            p = os.path.abspath(filename)
            known = (any(p.startswith(r) for r in self.roots) and p.endswith(".py") and not p.startswith(_OURS)
                     and "site-packages" not in p and f"{os.sep}.venv{os.sep}" not in p
                     and not any(p.startswith(x) for x in self.python))
            self._user[filename] = known
        return known

    def _hit(self, filename: str, line: int) -> bool:
        """Count one execution; False once the line reached the cap."""
        lines = self.counts.setdefault(filename, {})
        n = lines.get(line, 0)
        if n >= COVERAGE_CAP:
            return False
        lines[line] = n + 1
        return True

    def start(self) -> None:
        if self.backend == "monitoring":
            mon = sys.monitoring
            free = [i for i in (mon.COVERAGE_ID, 4, 5) if mon.get_tool(i) is None]
            if not free:  # the user runs under coverage.py or a debugger: leave them alone
                self.unavailable = True
                return
            self._tool = free[0]
            mon.use_tool_id(self._tool, "goodnight")

            def on_line(code, line):
                if not self._is_user(code.co_filename) or not self._hit(code.co_filename, line):
                    return mon.DISABLE
                return None

            mon.register_callback(self._tool, mon.events.LINE, on_line)
            mon.set_events(self._tool, mon.events.LINE)
        else:
            def local(frame, event, arg):
                if event == "line":
                    self._hit(frame.f_code.co_filename, frame.f_lineno)
                return local

            def global_(frame, event, arg):
                return local if self._is_user(frame.f_code.co_filename) else None

            sys.settrace(global_)
            threading.settrace(global_)
        self._on = True

    def stop(self) -> None:
        if not self._on:
            return
        self._on = False
        if self.backend == "monitoring":
            mon = sys.monitoring
            mon.set_events(self._tool, 0)
            mon.register_callback(self._tool, mon.events.LINE, None)
            mon.free_tool_id(self._tool)
        else:
            sys.settrace(None)
            threading.settrace(None)


def _items(tree: ast.AST, lines: list[str], counts: dict[int, int]):
    """(node, line, text) for every branch inside a loop of its own function whose body never ran."""

    loops = (ast.For, ast.AsyncFor, ast.While)
    scopes = (ast.FunctionDef, ast.AsyncFunctionDef, ast.Lambda, ast.ClassDef)

    def walk(node, in_loop):
        if isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef)) and node.name == "forward":
            return  # the model's config branches (checkpointing, flash attention), not the run's schedule
        if isinstance(node, ast.If) and in_loop:
            yield from branch(node)
        for field, value in ast.iter_fields(node):
            # a loop's body is in the loop; a function defined inside a loop is not (it may run once)
            sub = False if isinstance(node, scopes) else in_loop or (isinstance(node, loops) and field == "body")
            for child in value if isinstance(value, list) else [value]:
                if isinstance(child, ast.AST):
                    yield from walk(child, sub)

    def branch(node):
        hits = counts.get(node.lineno, 0)
        if hits < COVERAGE_MIN_HITS:
            return
        text = lines[node.lineno - 1].strip()
        if not _trivial(node.body) and counts.get(node.body[0].lineno, 0) == 0:
            yield node.lineno, text, hits
        orelse = node.orelse
        is_elif = (len(orelse) == 1 and isinstance(orelse[0], ast.If)
                   and lines[orelse[0].lineno - 1].lstrip().startswith("elif"))
        if orelse and not is_elif and not _trivial(orelse) and counts.get(orelse[0].lineno, 0) == 0:
            yield orelse[0].lineno, f"else of {text}", hits

    yield from walk(tree, False)


def _trivial(body: list[ast.stmt]) -> bool:
    """An exit: a body that ends in raise, break, continue or return (an error check, a stop), or a pass."""
    return isinstance(body[-1], (ast.Raise, ast.Break, ast.Continue, ast.Return)) or \
        (len(body) == 1 and isinstance(body[0], ast.Pass))


def step_gated(counts: dict[str, dict[int, int]]) -> list[dict]:
    """Branches inside a loop body that ran many times, never taken in any probe."""
    out = []
    for path in sorted(counts):
        try:
            source = open(path, encoding="utf-8").read()
            tree = ast.parse(source)
        except (OSError, SyntaxError, ValueError):
            continue
        lines = source.splitlines()
        for line, text, hits in sorted(set(_items(tree, lines, counts[path]))):
            out.append({"file": path, "line": line, "test": text, "hits": hits})
    return out
