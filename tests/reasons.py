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


def assert_reason_codes(check, expected) -> None:
    """``check.reasons`` are exactly ``expected``, in order: each a code, or ``(code, params)`` it carries.

    The order is the contract (the stated cause first, the other causes after it), so a test of a
    check with several causes names them all. Every entry is validated against its spec.
    """
    found = [(item.code, item.params) for item in check.reasons]
    assert [item.code for item in check.reasons] == [e if isinstance(e, str) else e[0] for e in expected], (
        found, check.summary)
    for item, entry in zip(check.reasons, expected):
        for name, value in ({} if isinstance(entry, str) else entry[1]).items():
            assert name in item.params and item.params[name] == value, (item.code, name, item.params, value)
    assert rc.reason_problems(check, labelled=True) == []
