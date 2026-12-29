"""The text a reader sees for one check: its finding, then its next step."""

from giraffe.check_verdicts import with_advice


def shown(check) -> str:
    return with_advice(check.summary, check.advice)
