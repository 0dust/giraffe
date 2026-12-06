import importlib.util
import json
import sys
from pathlib import Path

import pytest

_PATH = Path(__file__).resolve().parent.parent / "scripts" / "lint_ratchet.py"
_SPEC = importlib.util.spec_from_file_location("lint_ratchet", _PATH)
assert _SPEC and _SPEC.loader
lr = importlib.util.module_from_spec(_SPEC)
sys.modules["lint_ratchet"] = lr
_SPEC.loader.exec_module(lr)


def _fn(lines: int) -> str:
    return "def f():\n" + "    x = 1\n" * (lines - 1)


CASES = [
    ("file-too-long", "x = 1\n" * 401, "x = 1\n" * 400),
    ("function-too-long", _fn(61), _fn(60)),
    ("any-dict-field", "class M:\n    a: dict[str, Any]\n", "class M:\n    a: dict[str, int]\n"),
    (
        "optional-bag",
        "class M:\n" + "".join(f"    f{i}: int | None\n" for i in range(4)),
        "class M:\n" + "".join(f"    f{i}: int | None\n" for i in range(3)),
    ),
    ("literal-getattr", "getattr(o, 'name')\n", "getattr(o, name)\n"),
    (
        "isinstance-chain",
        "if isinstance(x, A):\n    pass\nelif isinstance(x, B):\n    pass\n"
        "elif isinstance(x, C):\n    pass\n",
        "if isinstance(x, A):\n    pass\nelif isinstance(x, B):\n    pass\nelse:\n    pass\n",
    ),
    ("final-str-constant", 'MODE: Final = "fast"\n', "MODE: Final = 3\n"),
    ("import-time-mutation", "REG = {}\nREG['a'] = 1\n", "REG = {'a': 1}\n"),
]


@pytest.mark.parametrize(("check", "bad", "good"), CASES, ids=[c[0] for c in CASES])
def test_custom_check(check: str, bad: str, good: str) -> None:
    assert lr.custom_counts(bad).get(check, 0) >= 1
    assert lr.custom_counts(good).get(check, 0) == 0


def test_boolop_isinstance_chain() -> None:
    src = "ok = isinstance(a, A) or isinstance(a, B) or isinstance(a, C)\n"
    assert lr.custom_counts(src)["isinstance-chain"] == 1


def test_mutator_call_at_module_level_only() -> None:
    assert lr.custom_counts("R.register(x)\n")["import-time-mutation"] == 1
    assert "import-time-mutation" not in lr.custom_counts("def f():\n    R.register(x)\n")


def _baseline(tmp_path: Path, counts: dict[str, int]) -> Path:
    path = tmp_path / "lint-baseline.json"
    path.write_text(json.dumps(counts))
    return path


def test_rise_fails(tmp_path: Path, capsys: pytest.CaptureFixture[str]) -> None:
    path = _baseline(tmp_path, {"ruff:E501": 2})
    assert lr.ratchet(path, {"ruff:E501": 3}, update=False) == 1
    assert "ruff:E501: 2 -> 3" in capsys.readouterr().out


def test_new_code_counts_as_rise(tmp_path: Path) -> None:
    path = _baseline(tmp_path, {"ruff:E501": 2})
    assert lr.ratchet(path, {"ruff:E501": 2, "ruff:B006": 1}, update=False) == 1


def test_drop_without_update_fails(tmp_path: Path, capsys: pytest.CaptureFixture[str]) -> None:
    path = _baseline(tmp_path, {"ruff:E501": 2, "custom:optional-bag": 1})
    assert lr.ratchet(path, {"ruff:E501": 1}, update=False) == 1
    out = capsys.readouterr().out
    assert "ruff:E501: 2 -> 1" in out and "custom:optional-bag: 1 -> 0" in out
    assert json.loads(path.read_text()) == {"ruff:E501": 2, "custom:optional-bag": 1}


def test_missing_baseline_fails(tmp_path: Path) -> None:
    path = tmp_path / "lint-baseline.json"
    assert lr.ratchet(path, {"ruff:E501": 1}, update=False) == 1
    assert not path.exists()


def test_missing_baseline_update_writes(tmp_path: Path) -> None:
    path = tmp_path / "lint-baseline.json"
    assert lr.ratchet(path, {"ruff:E501": 1}, update=True) == 0
    assert json.loads(path.read_text()) == {"ruff:E501": 1}


def test_unchanged_passes(tmp_path: Path) -> None:
    path = _baseline(tmp_path, {"ruff:E501": 2})
    assert lr.ratchet(path, {"ruff:E501": 2}, update=False) == 0


def test_update_lowers_and_removes(tmp_path: Path) -> None:
    path = _baseline(tmp_path, {"ruff:E501": 2, "custom:optional-bag": 1})
    assert lr.ratchet(path, {"ruff:E501": 1}, update=True) == 0
    assert json.loads(path.read_text()) == {"ruff:E501": 1}


def test_update_refuses_raise(tmp_path: Path) -> None:
    path = _baseline(tmp_path, {"ruff:E501": 2})
    assert lr.ratchet(path, {"ruff:E501": 5}, update=True) == 1
    assert json.loads(path.read_text()) == {"ruff:E501": 2}
