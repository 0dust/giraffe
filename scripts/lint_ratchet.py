"""Lint ratchet: strict lint/type/size counts over src/giraffe may only go down.

Usage: python scripts/lint_ratchet.py [--update]
Compares current counts with lint-baseline.json; exits 1 if any sensor rose.
--update rewrites the baseline but refuses if any count would rise.
"""

from __future__ import annotations

import argparse
import ast
import json
import subprocess
import sys
from collections import Counter
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
SRC = ROOT / "src" / "giraffe"
STATIC = SRC / "static"
BASELINE = ROOT / "lint-baseline.json"

RUFF_SELECT = (
    "E,W,F,I,B,UP,SIM,RET,ARG,ANN,FBT,BLE,TRY,PL,C90,ERA,T20,PIE,PERF,TC,RUF,S110,TID"
)
RUFF_CONFIG = (
    "lint.mccabe.max-complexity=8",
    "lint.pylint.max-branches=8",
    "lint.pylint.max-returns=4",
    "lint.pylint.max-statements=40",
    "lint.pylint.max-args=4",
    "lint.pylint.max-nested-blocks=3",
    'lint.flake8-tidy-imports.banned-api."typing.Any".msg="no Any"',
    'lint.flake8-tidy-imports.banned-api."typing.cast".msg="no cast"',
)
MAX_FILE_LINES = 400
MAX_FUNC_LINES = 60
MAX_OPTIONAL_FIELDS = 3
MUTATORS = frozenset({"append", "extend", "update", "add", "insert", "setdefault", "register"})
BRANCH_NODES = (
    ast.If, ast.IfExp, ast.For, ast.AsyncFor, ast.While, ast.Try, ast.ExceptHandler,
    ast.match_case, ast.BoolOp, ast.comprehension,
)

Counts = dict[str, int]


def _is_isinstance(node: ast.expr) -> bool:
    if isinstance(node, ast.UnaryOp) and isinstance(node.op, ast.Not):
        node = node.operand
    return (
        isinstance(node, ast.Call)
        and isinstance(node.func, ast.Name)
        and node.func.id == "isinstance"
    )


def _isinstance_chain_len(node: ast.If) -> int:
    """Length of an if/elif chain whose every test is an isinstance() call."""
    length = 0
    current: ast.stmt = node
    while isinstance(current, ast.If) and _is_isinstance(current.test):
        length += 1
        if len(current.orelse) != 1:
            break
        current = current.orelse[0]
    return length


def _elif_children(tree: ast.Module) -> set[int]:
    return {
        id(n.orelse[0])
        for n in ast.walk(tree)
        if isinstance(n, ast.If) and len(n.orelse) == 1 and isinstance(n.orelse[0], ast.If)
    }


def _class_checks(cls: ast.ClassDef, found: Counter[str]) -> None:
    fields = [s.annotation for s in cls.body if isinstance(s, ast.AnnAssign)]
    texts = [ast.unparse(a).replace(" ", "") for a in fields]
    # any-dict-field: a class field annotated dict[str, Any] or dict[str, object].
    found["any-dict-field"] += sum(
        t.endswith(("dict[str,Any]", "dict[str,object]")) for t in texts
    )
    optional = sum("|None" in t or t.startswith("Optional[") for t in texts)
    # optional-bag: a class with more than 3 optional (X | None) fields.
    if optional > MAX_OPTIONAL_FIELDS:
        found["optional-bag"] += 1


def _module_checks(tree: ast.Module, found: Counter[str]) -> None:
    for stmt in tree.body:
        # final-str-constant: module-level `NAME: Final = "str"` / `Final[str] = "str"`.
        if (
            isinstance(stmt, ast.AnnAssign)
            and ast.unparse(stmt.annotation).split("[")[0].endswith("Final")
            and isinstance(stmt.value, ast.Constant)
            and isinstance(stmt.value.value, str)
        ):
            found["final-str-constant"] += 1
        # import-time-mutation: module-level `x.append/update/register(...)` or `x[k] = v`.
        if (
            isinstance(stmt, ast.Expr)
            and isinstance(stmt.value, ast.Call)
            and isinstance(stmt.value.func, ast.Attribute)
            and stmt.value.func.attr in MUTATORS
        ) or (
            isinstance(stmt, ast.Assign)
            and any(isinstance(t, ast.Subscript) for t in stmt.targets)
        ):
            found["import-time-mutation"] += 1


def custom_counts(source: str) -> Counts:
    """Custom AST check counts for one module's source text."""
    found: Counter[str] = Counter()
    tree = ast.parse(source)
    # file-too-long: module longer than 400 lines.
    if len(source.splitlines()) > MAX_FILE_LINES:
        found["file-too-long"] += 1
    _module_checks(tree, found)
    elifs = _elif_children(tree)
    for node in ast.walk(tree):
        if isinstance(node, ast.FunctionDef | ast.AsyncFunctionDef):
            # function-too-long: def spans more than 60 lines.
            end = node.end_lineno or node.lineno
            if end - node.lineno + 1 > MAX_FUNC_LINES:
                found["function-too-long"] += 1
        elif isinstance(node, ast.ClassDef):
            _class_checks(node, found)
        elif isinstance(node, ast.Call) and isinstance(node.func, ast.Name):
            # literal-getattr: getattr/hasattr with a string-literal attribute name.
            if (
                node.func.id in {"getattr", "hasattr"}
                and len(node.args) >= 2
                and isinstance(node.args[1], ast.Constant)
                and isinstance(node.args[1].value, str)
            ):
                found["literal-getattr"] += 1
        elif isinstance(node, ast.If) and id(node) not in elifs:
            # isinstance-chain: if/elif chain of >= 3 isinstance tests.
            if _isinstance_chain_len(node) >= 3:
                found["isinstance-chain"] += 1
        if isinstance(node, ast.BoolOp) and sum(map(_is_isinstance, node.values)) >= 3:
            found["isinstance-chain"] += 1
    return dict(found)


def branch_count(source: str) -> int:
    return sum(isinstance(n, BRANCH_NODES) for n in ast.walk(ast.parse(source)))


def _run_json(cmd: list[str]) -> object:
    proc = subprocess.run(cmd, cwd=ROOT, capture_output=True, text=True, check=False)
    try:
        parsed: object = json.loads(proc.stdout)
    except json.JSONDecodeError:
        sys.exit(f"lint_ratchet: could not parse output of {cmd[0]}:\n{proc.stderr}")
    return parsed


def _dicts(value: object) -> list[dict[str, object]]:
    if not isinstance(value, list):
        return []
    items: list[object] = list(value)  # pyright: ignore[reportUnknownArgumentType]
    return [{str(k): v for k, v in i.items()} for i in items if isinstance(i, dict)]  # pyright: ignore[reportUnknownVariableType, reportUnknownArgumentType]


def ruff_counts() -> Counts:
    cmd = [sys.executable, "-m", "ruff", "check", "src", "--select", RUFF_SELECT]
    for option in RUFF_CONFIG:
        cmd += ["--config", option]
    cmd += ["--output-format", "json", "--exit-zero", "--no-cache"]
    codes = Counter(str(d.get("code") or "syntax") for d in _dicts(_run_json(cmd)))
    return {f"ruff:{k}": v for k, v in codes.items()}


def pyright_counts() -> Counts:
    cmd = [sys.executable, "-m", "pyright", "--outputjson", "-p", "pyrightconfig.strict.json"]
    reports = _dicts([_run_json(cmd)])
    diags = reports[0].get("generalDiagnostics") if reports else None
    rules = Counter(
        str(d.get("rule") or "unknown") for d in _dicts(diags) if d.get("severity") == "error"
    )
    return {f"pyright:{k}": v for k, v in rules.items()}


def collect() -> Counts:
    counts: Counts = {}
    custom: Counter[str] = Counter()
    loc = branches = 0
    for path in sorted(SRC.rglob("*.py")):
        source = path.read_text(encoding="utf-8")
        custom.update(custom_counts(source))
        loc += len(source.splitlines())
        branches += branch_count(source)
    web = [p for p in STATIC.rglob("*") if p.suffix in {".js", ".css"}]
    counts.update({f"custom:{k}": v for k, v in custom.items()})
    counts["total:src_loc"] = loc
    counts["total:branches"] = branches
    counts["total:js_css_loc"] = sum(
        len(p.read_text(encoding="utf-8").splitlines()) for p in web
    )
    counts.update(ruff_counts())
    counts.update(pyright_counts())
    return {k: v for k, v in counts.items() if v}


def rises(old: Counts, new: Counts) -> list[str]:
    """Sensors whose count rose; a sensor absent from the baseline counts as 0."""
    return [
        f"{key}: {old.get(key, 0)} -> {value}"
        for key, value in sorted(new.items())
        if value > old.get(key, 0)
    ]


def load_baseline(path: Path) -> Counts:
    if not path.exists():
        return {}
    raw: object = json.loads(path.read_text(encoding="utf-8"))
    if not isinstance(raw, dict):
        return {}
    pairs: list[tuple[object, object]] = list(raw.items())  # pyright: ignore[reportUnknownArgumentType, reportUnknownMemberType]
    return {str(k): v for k, v in pairs if isinstance(v, int)}


def write_baseline(path: Path, counts: Counts) -> None:
    path.write_text(json.dumps(counts, indent=2, sort_keys=True) + "\n", encoding="utf-8")


def ratchet(path: Path, new: Counts, *, update: bool) -> int:
    if not path.exists():
        if update:
            write_baseline(path, new)
            print(f"lint ratchet: wrote {path.name}")
            return 0
        print(f"lint ratchet: {path.name} missing; run --update")
        return 1
    old = load_baseline(path)
    risen = rises(old, new)
    if risen:
        print("lint ratchet: counts rose (fix them; the baseline may only go down):")
        for line in risen:
            print(f"  {line}")
        return 1
    lowered = [f"{k}: {v} -> {new.get(k, 0)}" for k, v in sorted(old.items()) if new.get(k, 0) < v]
    if lowered and not update:
        print("lint ratchet: counts dropped; run --update to lock in:")
        for line in lowered:
            print(f"  {line}")
        return 1
    if update:
        write_baseline(path, new)
        print(f"lint ratchet: wrote {path.name}")
        return 0
    print("lint ratchet: ok")
    return 0


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--update", action="store_true", help="rewrite baseline (lower only)")
    args = parser.parse_args(argv)
    update: bool = args.update
    return ratchet(BASELINE, collect(), update=update)


if __name__ == "__main__":
    raise SystemExit(main())
