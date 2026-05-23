"""The governed refinement loop -- what earns "work as long as it needs to."

Each round: verify the IR, and if it isn't clean, hand the located violations to a
Reviser that regenerates *only the offending nodes*. The loop is governed by three
guards so it makes real progress and always terminates:

  - gradient:    weighted violation score, tracked across rounds.
  - termination: stop when hard violations == 0 AND the soft judge has plateaued
                 AND we are within budget.
  - oscillation: if the exact set of violations recurs, we are cycling
                 (fix-A-breaks-B); escalate instead of burning the budget.

The Reviser is injected, so the loop logic is deterministic and testable without an
LLM; `LLMReviser` is the production implementation.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Callable, Literal, Protocol

from lighthouse.ir import DeckIR
from lighthouse.verify import Violation, hard_count, run_all, weighted_score

Status = Literal["converged", "oscillation", "budget_exhausted"]


def plateaued(scores: list[float], patience: int, epsilon: float) -> bool:
    """True once the last `patience` score gains all fall below epsilon (diminishing returns)."""
    if len(scores) <= patience:
        return False
    recent = scores[-(patience + 1) :]
    return all(b - a < epsilon for a, b in zip(recent, recent[1:]))


class Reviser(Protocol):
    def __call__(self, ir: DeckIR, violations: list[Violation]) -> DeckIR: ...


class Judge(Protocol):
    def score(self, ir: DeckIR) -> float: ...  # higher is better


@dataclass
class LoopResult:
    ir: DeckIR
    status: Status
    iterations: int
    final_violations: list[Violation]
    score_history: list[int] = field(default_factory=list)


class LoopController:
    def __init__(
        self,
        reviser: Reviser,
        judge: Judge | None = None,
        max_iterations: int = 10,
        plateau_patience: int = 2,
        plateau_epsilon: float = 0.01,
    ):
        self.reviser = reviser
        self.judge = judge
        self.max_iterations = max_iterations
        self.plateau_patience = plateau_patience
        self.plateau_epsilon = plateau_epsilon

    def run(self, ir: DeckIR) -> LoopResult:
        score_history: list[int] = []
        judge_history: list[float] = []
        seen: set[frozenset[tuple[str, str]]] = set()
        iterations = 0

        while True:
            violations = run_all(ir)
            score_history.append(weighted_score(violations))
            if self.judge is not None:
                judge_history.append(self.judge.score(ir))

            if hard_count(violations) == 0 and self._plateaued(judge_history):
                return LoopResult(ir, "converged", iterations, violations, score_history)

            if iterations >= self.max_iterations:
                return LoopResult(
                    ir, "budget_exhausted", iterations, violations, score_history
                )

            # Oscillation only applies while we're chasing hard violations. Once the
            # deck is hard-clean and we're merely polishing for the judge, a stable
            # (often empty) violation set is expected, not a cycle.
            if hard_count(violations) > 0:
                signature = frozenset((v.constraint, v.location) for v in violations)
                if signature in seen:
                    return LoopResult(
                        ir, "oscillation", iterations, violations, score_history
                    )
                seen.add(signature)

            ir = self.reviser(ir, violations)
            iterations += 1

    def _plateaued(self, judge_history: list[float]) -> bool:
        """With no judge, the hard gate alone decides. With a judge, stop on diminishing returns."""
        if self.judge is None:
            return True
        return plateaued(judge_history, self.plateau_patience, self.plateau_epsilon)
