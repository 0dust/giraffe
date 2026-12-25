"""Static backstop for the real-time guard (design section 4, A6).

Flags, inside test functions (including nested defs and lambdas in them):
- ``asyncio.sleep(<numeric literal> > 0)``
- ``time.sleep(<numeric literal> > 0.005)``
- ``<expr>.wait(<numeric literal> > 0.005)`` or ``.wait(timeout=<literal>)``, any receiver
  except the ``asyncio`` module (``Event().wait``, ``Condition().wait``, ``proc.wait`` ...)

Exemptions:
- the test is ``realtime``-marked: a decorator, class decorator or module ``pytestmark``
  whose source mentions ``realtime`` (directly or through a module-level name bound
  to such an expression);
- a baseline list holds the test (any node id equal to it or parametrised from it);
- ``asyncio.sleep`` only: the test is a *sync* function that reaches ``run_virtual`` or
  ``VirtualLoop`` (directly or through same-module helpers, transitively) and reaches
  no real loop (``asyncio.run``, ``asyncio.Runner(...)`` without ``loop_factory=VirtualLoop``,
  ``new_event_loop``), again transitively through same-module helpers.

Approximation (conservative): helpers imported from other modules are opaque, so a
test that only reaches ``run_virtual`` through another module is *not* exempt (a false
positive; it goes in the baseline list). An ``async def`` test runs on pytest-asyncio's
real loop and is never exempt. A plain ``asyncio.run`` anywhere in the reachable code
cancels the exemption, so that case has no false negatives. Non-literal delays
(names, arithmetic) are not inspected; the runtime guard covers them.
"""
from __future__ import annotations

import ast
from pathlib import Path

SLEEP_THRESHOLD = 0.005
VIRTUAL_NAMES = {"run_virtual", "run_load_virtual", "VirtualLoop"}  # run_load_virtual: tests.test_concurrent_load wrapper


def _literal(node) -> float | None:
    if isinstance(node, ast.Constant) and isinstance(node.value, (int, float)) and not isinstance(node.value, bool):
        return float(node.value)
    return None


def _dotted(node) -> str:
    if isinstance(node, ast.Name):
        return node.id
    if isinstance(node, ast.Attribute):
        return f"{_dotted(node.value)}.{node.attr}"
    return ""


def _offences(fn) -> list[tuple[int, str]]:
    found = []
    for node in ast.walk(fn):
        if not isinstance(node, ast.Call) or not isinstance(node.func, ast.Attribute):
            continue
        name = _dotted(node.func)
        arg = node.args[0] if node.args else next((k.value for k in node.keywords if k.arg in {"delay", "secs", "timeout"}), None)
        value = _literal(arg) if arg is not None else None
        if value is None:
            continue
        if name == "asyncio.sleep" and value > 0:
            found.append((node.lineno, f"asyncio.sleep({value:g})"))
        elif name == "time.sleep" and value > SLEEP_THRESHOLD:
            found.append((node.lineno, f"time.sleep({value:g})"))
        elif node.func.attr == "wait" and _dotted(node.func.value) != "asyncio" and value > SLEEP_THRESHOLD:
            found.append((node.lineno, f"{ast.unparse(node.func)}({value:g})"))
    return found


def _calls(fn) -> set[str]:
    return {node.func.id for node in ast.walk(fn) if isinstance(node, ast.Call) and isinstance(node.func, ast.Name)}


def _reaches_virtual(fn) -> bool:
    return any(isinstance(node, ast.Name) and node.id in VIRTUAL_NAMES for node in ast.walk(fn))


def _reaches_real(fn) -> bool:
    for node in ast.walk(fn):
        if isinstance(node, ast.Call):
            name = _dotted(node.func)
            if name in {"asyncio.run", "asyncio.new_event_loop"}:
                return True
            if name == "asyncio.Runner" and not any(
                    k.arg == "loop_factory" and _dotted(k.value).endswith("VirtualLoop") for k in node.keywords):
                return True
    return False


def _closure(helpers: dict, seed) -> set[str]:
    names = {name for name, fn in helpers.items() if seed(fn)}
    changed = True
    while changed:
        changed = False
        for name, fn in helpers.items():
            if name not in names and _calls(fn) & names:
                names.add(name)
                changed = True
    return names


def _mentions_realtime(node, realtime_names: set[str]) -> bool:
    text = ast.unparse(node)
    return "realtime" in text or any(isinstance(n, ast.Name) and n.id in realtime_names for n in ast.walk(node))


def scan_source(source: str, relpath: str, exempt_ids: set[str] = frozenset()) -> list[str]:
    tree = ast.parse(source)
    helpers = {n.name: n for n in tree.body if isinstance(n, (ast.FunctionDef, ast.AsyncFunctionDef))}
    realtime_names = set()
    module_realtime = False
    for node in tree.body:
        if isinstance(node, ast.Assign) and "realtime" in ast.unparse(node.value):
            for target in node.targets:
                if isinstance(target, ast.Name):
                    realtime_names.add(target.id)
                    module_realtime |= target.id == "pytestmark"
    virtual = _closure(helpers, _reaches_virtual)
    real = _closure(helpers, _reaches_real)

    def reach(fn, names, seed):
        return seed(fn) or bool(_calls(fn) & names)

    def check(fn, prefix, class_realtime):
        nodeid = f"{relpath}::{prefix}{fn.name}"
        if module_realtime or class_realtime or any(_mentions_realtime(d, realtime_names) for d in fn.decorator_list):
            return []
        if any(i == nodeid or i.startswith(nodeid + "[") for i in exempt_ids):
            return []
        sync_virtual = (isinstance(fn, ast.FunctionDef) and reach(fn, virtual, _reaches_virtual)
                        and not reach(fn, real, _reaches_real))
        return [f"{nodeid} line {line}: {what}" for line, what in _offences(fn)
                if not (sync_virtual and what.startswith("asyncio.sleep"))]

    problems = []
    for node in tree.body:
        if isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef)) and node.name.startswith("test"):
            problems += check(node, "", False)
        elif isinstance(node, ast.ClassDef) and node.name.startswith("Test"):
            class_realtime = any(_mentions_realtime(d, realtime_names) for d in node.decorator_list)
            for item in node.body:
                if isinstance(item, (ast.FunctionDef, ast.AsyncFunctionDef)) and item.name.startswith("test"):
                    problems += check(item, f"{node.name}::", class_realtime)
    return problems


def scan_tree(tests_dir: Path, exempt_ids: set[str]) -> list[str]:
    problems = []
    for path in sorted(tests_dir.glob("test_*.py")):
        problems += scan_source(path.read_text(), f"tests/{path.name}", exempt_ids)
    return problems
