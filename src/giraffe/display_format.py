"""Number, duration and text-width rules shared by every text surface.

``number`` and ``elapsed`` port ``number`` and ``elapsed`` in ``static/app.js``; a parity test keeps them in
step. ``display_width`` and ``pad`` measure terminal columns rather than code points.
"""
from __future__ import annotations

import unicodedata
from decimal import ROUND_HALF_UP, Decimal


def number(value: float | int | None, digits: int = 0) -> str:
    """Grouped digits with at most ``digits`` decimals, as ``Number.toLocaleString`` renders them."""
    if value is None:
        return "—"
    rounded = Decimal(str(value)).quantize(Decimal(1).scaleb(-digits), rounding=ROUND_HALF_UP)
    text = f"{rounded:,.{digits}f}"
    return text.rstrip("0").rstrip(".") if digits else text


def plain_number(value: float | int | None) -> str:
    """Three significant digits, whole and grouped from 100 up, never an exponent."""
    if value is None:
        return "—"
    return f"{value:,.0f}" if abs(value) >= 100 else f"{Decimal(f'{value:.3g}'):f}"


def quantity(value: float | int | None, unit: str) -> str:
    """A measured value with its unit; milliseconds that would round to 1,000 or more read in seconds."""
    if value is None:
        return "—"
    if unit in {"ms", "ms/token"} and abs(value) >= 999.5:
        value, unit = value / 1000, unit.removeprefix("m")
    return f"{plain_number(value)} {unit}"


def elapsed(seconds: float | None) -> str:
    """``5.5s`` below a minute, then ``3m 1s``."""
    if seconds is None:
        return "—"
    if seconds < 60:
        return f"{number(seconds, 1)}s"
    return f"{int(seconds // 60)}m {int(seconds % 60)}s"


def memory_size(value: int) -> str:
    """Bytes as ``memorySize`` in ``static/run-view.mjs`` renders a measured value."""
    return f"{number(value / 1024**3, 2)} GiB" if value >= 1024**3 else f"{number(value / 1024**2, 1)} MiB"


def display_width(text: str) -> int:
    """Columns the text occupies: wide and fullwidth characters take two, combining marks none."""
    return sum(0 if unicodedata.combining(char) or unicodedata.category(char) in {"Mn", "Me", "Cf"} else
               2 if unicodedata.east_asian_width(char) in {"W", "F"} else 1 for char in text)


def pad(text: str, width: int) -> str:
    """Left-align ``text`` in ``width`` columns."""
    return text + " " * max(0, width - display_width(text))
