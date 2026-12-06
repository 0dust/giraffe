"""Compare variant verdict statistics: an exact two-sided sign test with a Bonferroni correction.

A round counts only when the reference and the other question both have a measured value.
Equal values count as neither a win nor a loss. A win means the other question's value is
smaller (faster). The sign test uses wins and losses only; "won X of Y rounds" counts ties in Y.
"""

from __future__ import annotations

import math
from statistics import median

ALPHA = 0.05
FASTER, SLOWER, INCONCLUSIVE = "Faster", "Slower", "Inconclusive"
TOO_FEW_ROUNDS = "Too few rounds"
NOT_MEASURED = "Not measured"


def sign_test_p(wins: int, losses: int) -> float:
    """Two-sided exact sign test: min(1, 2 * P(Binomial(n, 1/2) <= min(wins, losses)))."""
    n = wins + losses
    if n == 0:
        return 1.0
    tail = sum(math.comb(n, i) for i in range(min(wins, losses) + 1)) / 2 ** n
    return min(1.0, 2 * tail)


def alpha_for(variants: int) -> float:
    """Bonferroni: 0.05 divided by the number of questions compared with the reference."""
    return ALPHA / max(1, variants)


def minimum_rounds(variants: int) -> int:
    """Fewest rounds whose unanimous result passes the corrected test (k=1: 6, k=3: 7, k=10: 9)."""
    alpha, n = alpha_for(variants), 1
    while 2 * 0.5 ** n > alpha:
        n += 1
    return n


def timing_verdict(pairs: list[tuple[float | None, float | None]], variants: int) -> dict:
    """Verdict for (reference, other) values per round; None means not measured that round."""
    differences = [other - reference for reference, other in pairs if reference is not None and other is not None]
    wins = sum(value < 0 for value in differences)
    losses = sum(value > 0 for value in differences)
    counted = len(differences)
    alpha, minimum = alpha_for(variants), minimum_rounds(variants)
    p_value = sign_test_p(wins, losses)
    reason = None
    if not counted:
        verdict, reason = INCONCLUSIVE, NOT_MEASURED
    elif counted < minimum:
        verdict, reason = INCONCLUSIVE, TOO_FEW_ROUNDS
    elif p_value <= alpha and wins > losses:
        verdict = FASTER
    elif p_value <= alpha and losses > wins:
        verdict = SLOWER
    else:
        verdict = INCONCLUSIVE
    return {"verdict": verdict, "reason": reason, "wins": wins, "losses": losses, "ties": counted - wins - losses,
            "rounds": counted, "won": f"won {wins} of {counted} rounds",
            "median_difference_ms": median(differences) if differences else None,
            "p_value": p_value, "alpha": alpha, "minimum_rounds": minimum}
