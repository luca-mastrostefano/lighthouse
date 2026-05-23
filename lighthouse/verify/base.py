"""Constraint interface and the located Violation it returns.

A constraint is a deterministic check over the IR. It never calls an LLM and never
does arithmetic the LLM was trusted to do — that is the whole point of the gate.
Each Violation carries a location and a suggested fix so the loop can regenerate the
offending node specifically, rather than the whole deck.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Literal, Protocol, runtime_checkable

Severity = Literal["hard", "warn", "style"]


@dataclass(frozen=True)
class Violation:
    constraint: str
    severity: Severity
    location: str  # claim id, node id, or "slide:N"
    message: str
    suggested_fix: str = ""


@runtime_checkable
class Constraint(Protocol):
    name: str
    severity: Severity

    def check(self, ir) -> list[Violation]: ...
