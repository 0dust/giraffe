"""Source mutants for timing assertions (design section 5, amendment A2).

Each area module defines ``MUTANTS``: a list of :class:`Mutant`. A mutant is an
exact ``(file, old, new)`` replacement that ``scripts/timing_mutants.py`` applies
to a temporary copy of the tree, never to the worktree.
"""
from __future__ import annotations

from dataclasses import dataclass, field


@dataclass(frozen=True)
class Mutant:
    id: str
    file: str                 # repository-relative path of the mutated line
    old: str                  # must occur exactly once in ``file``
    new: str
    targets: tuple[str, ...]  # node ids (or files); at least one must fail
    expect: str = "AssertionError"  # exception type name, or a substring of the failure message
    note: str = ""
    extra: dict = field(default_factory=dict)
