"""``assert_reasons``: the one way a test asserts a verdict reason (counted by the G4 gate)."""
from __future__ import annotations

from giraffe import reason_codes as rc


def assert_reasons(check, code: str, *, sentence: str, **params) -> None:
    """``check`` leads with ``code`` and these params, and its summary states ``sentence``.

    Tying the code to its sentence catches a stale reason left by a same-status rewrite; where the
    sentence states a cause the facts do not establish, it pins that unchanged sentence beside the
    true code.
    """
    assert check.reasons, f"{check.target}/{check.id} ({check.status}) has no reasons: {check.summary!r}"
    first = check.reasons[0]
    assert first.code == code, (first.code, code, check.summary)
    for name, value in params.items():
        assert name in first.params and first.params[name] == value, (name, first.params, value)
    assert sentence in check.summary, (sentence, check.summary)
    assert rc.reason_problems(check, labelled=True) == []
