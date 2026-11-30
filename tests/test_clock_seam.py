"""Every product time read goes through giraffe.clock; exemptions are explicit and reasoned."""

import ast
import io
from pathlib import Path
import re
import time
import tokenize

import pytest

from giraffe import clock

SRC = Path(__file__).resolve().parents[1] / "src" / "giraffe"
SEAMED = {"monotonic", "perf_counter", "monotonic_ns", "perf_counter_ns", "time_ns"}
# Clock reads with no seam equivalent: banned outright (exemptible with a reason).
BANNED = SEAMED | {"clock_gettime", "clock_gettime_ns", "process_time", "process_time_ns",
                   "thread_time", "thread_time_ns", "get_clock_info"}
EXEMPT = re.compile(r"#\s*clock:\s*real-time\b(?:\s*\(([^)]*)\))?")


def _exempt_lines(source):
    """Lines whose real COMMENT token is a seam exemption (not a string that looks like one)."""
    lines = set()
    for token in tokenize.generate_tokens(io.StringIO(source).readline):
        if token.type == tokenize.COMMENT and EXEMPT.search(token.string):
            lines.add(token.start[0])
    return lines


def _is_time_module_load(node):
    """importlib.import_module('time'), __import__('time') or sys.modules['time']."""
    if isinstance(node, ast.Call) and node.args and isinstance(node.args[0], ast.Constant) \
            and node.args[0].value == "time":
        func = node.func
        return (isinstance(func, ast.Name) and func.id in {"__import__", "import_module"}) or (
            isinstance(func, ast.Attribute) and func.attr == "import_module")
    if isinstance(node, ast.Subscript) and isinstance(node.slice, ast.Constant) and node.slice.value == "time":
        value = node.value
        return isinstance(value, ast.Attribute) and value.attr == "modules"
    return False


def violations(source, filename="<src>"):
    """(line, text) for each unseamed read of the stdlib time module.

    Flags: ``alias.<banned>``; any other load of the module name that is not
    ``alias.<attribute>`` (``T = time``, ``getattr(time, ...)``, passing it on);
    from-imports of banned names or ``*``; dynamic loads of the module. A real
    ``# clock: real-time (reason)`` comment exempts exactly one hit on its line.
    """
    tree, lines, hits = ast.parse(source, filename), source.splitlines(), []
    aliases = {a.asname or a.name for node in ast.walk(tree) if isinstance(node, ast.Import)
               for a in node.names if a.name == "time"}
    parents = {child: node for node in ast.walk(tree) for child in ast.iter_child_nodes(node)}
    for node in ast.walk(tree):
        if isinstance(node, ast.ImportFrom) and node.module == "time" and node.level == 0:
            hits += [node.lineno] * len([a for a in node.names if a.name in BANNED or a.name == "*"])
        elif isinstance(node, ast.Name) and node.id in aliases and isinstance(node.ctx, ast.Load):
            parent = parents.get(node)
            if not (isinstance(parent, ast.Attribute) and parent.value is node) or parent.attr in BANNED:
                hits.append(node.lineno)
        elif _is_time_module_load(node):
            hits.append(node.lineno)
    exempt, found, used = _exempt_lines(source), [], set()
    for number in sorted(hits):
        if number in exempt and number not in used:
            used.add(number)
            continue
        found.append((number, lines[number - 1].strip()))
    return found


def test_product_time_reads_go_through_the_clock_seam():
    found = [f"{path.relative_to(SRC)}:{line}: {text}" for path in sorted(SRC.rglob("*.py"))
             if path.name != "clock.py" for line, text in violations(path.read_text(), str(path))]
    assert not found, "Read time through giraffe.clock (or exempt with '# clock: real-time (reason)'):\n" + "\n".join(found)


def test_every_exemption_names_a_reason():
    exemptions = []
    for path in sorted(SRC.rglob("*.py")):
        if path.name == "clock.py":
            continue
        text = path.read_text()
        lines = text.splitlines()
        exemptions += [(path.relative_to(SRC), number, EXEMPT.search(lines[number - 1])[1])
                       for number in sorted(_exempt_lines(text))]
    assert exemptions, "expected the documented evidence-writer exemptions"
    assert not [e for e in exemptions if not (e[2] or "").strip()], exemptions


def test_scanner_catches_aliases_from_imports_and_unreasoned_exemptions():
    assert [n for n, _ in violations(
        "import time as _t\nx = _t.monotonic()\nfrom time import perf_counter_ns, sleep\n"
        "y = time.time_ns()\nimport time\nz = time.perf_counter  # clock: real-time (ok)\n")] == [2, 3, 4]
    assert not violations("import time\ntime.sleep(1); time.time()\nfrom giraffe import clock\nclock.monotonic()\n")
    assert not EXEMPT.search("x  # clock: real-time")[1]


class Fixed:
    def __init__(self, value): self.value = value
    def monotonic(self): return self.value
    perf_counter = monotonic
    def monotonic_ns(self): return int(self.value * 1e9)
    perf_counter_ns = time_ns = monotonic_ns


def test_install_nests_and_restores_even_on_error():
    assert clock._source is time
    with clock.install(Fixed(1)) as outer:
        assert (clock.monotonic(), clock.perf_counter(), clock.time_ns()) == (1, 1, 10**9)
        try:
            with clock.install(Fixed(2)):
                assert clock.monotonic() == 2 and clock.perf_counter_ns() == 2 * 10**9
                raise RuntimeError
        except RuntimeError:
            pass
        assert clock._source is outer and clock.monotonic_ns() == 10**9
    assert clock._source is time and clock.monotonic() <= time.monotonic()


def test_thread_sleep_defaults_to_real_sleep_and_defers_to_the_source():
    slept = []
    source = Fixed(0)
    source.thread_sleep = slept.append
    with clock.install(source):
        clock.thread_sleep(.5)
    assert slept == [.5]
    began = time.monotonic()
    clock.thread_sleep(0)
    assert time.monotonic() >= began


BYPASSES = {
    "alias": "T = time\nx = T.monotonic()\n",
    "getattr": "x = getattr(time, 'monotonic')()\n",
    "passed_on": "def f(m=time): return m.perf_counter()\n",
    "clock_gettime": "x = time.clock_gettime(time.CLOCK_MONOTONIC)\n",
    "clock_gettime_ns": "x = time.clock_gettime_ns(1)\n",
    "process_time": "x = time.process_time()\n",
    "thread_time": "x = time.thread_time()\n",
    "from_import": "from time import thread_time\n",
    "import_module": "import importlib\nm = importlib.import_module('time')\n",
    "dunder_import": "m = __import__('time')\n",
    "sys_modules": "import sys\nm = sys.modules['time']\n",
    "string_exemption": "x = time.monotonic(); s = '# clock: real-time (not a comment)'\n",
    "one_exemption_two_reads": "x = time.monotonic() - time.monotonic()  # clock: real-time (one only)\n",
}


@pytest.mark.parametrize("name", sorted(BYPASSES))
def test_planted_bypass_in_a_product_copy_is_caught(tmp_path, name):
    copy = tmp_path / "runner.py"
    copy.write_text((SRC / "runner.py").read_text())
    assert not violations(copy.read_text(), str(copy))
    copy.write_text(copy.read_text() + "\nimport time\n" + BYPASSES[name])
    assert violations(copy.read_text(), str(copy)), name


def test_allowed_reads_and_a_real_exemption_pass():
    assert not violations("import time\ntime.sleep(1); x = time.time(); time.strftime('%Y')\n")
    assert not violations("import time\nx = time.monotonic()  # clock: real-time (reason)\n")


def test_interleaved_installs_fail_loudly():
    outer, inner = clock.install(Fixed(1)), clock.install(Fixed(2))
    outer.__enter__()
    second = inner.__enter__()
    try:
        with pytest.raises(AssertionError, match="out of order"):
            outer.__exit__(None, None, None)
    finally:
        clock._source = second
        inner.__exit__(None, None, None)  # close the inner generator in order
        clock._source = time
