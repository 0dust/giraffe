"""Consume strict-mode violations a test provokes on purpose."""
from giraffe import states


def take_violations() -> list[str]:
    """Return and clear recorded undeclared state writes so teardown does not fail on them."""
    violations, states.STRICT_VIOLATIONS[:] = list(states.STRICT_VIOLATIONS), []
    return violations
