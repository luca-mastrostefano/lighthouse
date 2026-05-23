"""The phased agent process: a predictable state machine over the formal gate.

The agent never free-runs. It advances through fixed phases (intake -> structure ->
expand -> detail -> finalize). Two checking cadences are enforced:

  - Per-delta: after every step (a new node/claim/assumption), the phase's scoped
    constraints run for early, localized detection. Advisory -- recorded in the trace.
  - Per-checkpoint: at each phase boundary (and per slide in the Detail phase), the
    agent critiques the work and repairs hard violations until clean. Blocking -- a
    phase cannot be left with open hard violations; if repair doesn't converge within
    the fix budget, the orchestrator escalates with the exact blockers.

Steps, critic and reviser are injected, so the orchestration is deterministic and
testable without an LLM (the production wiring supplies LLM-backed versions). Critique
findings are returned as `Violation`s, so formal defects and critique flow through one
channel.

The full execution `trace` is the auditable record of what the agent did and why.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Callable, Literal

from lighthouse.ir import DeckIR
from lighthouse.loop.controller import Judge
from lighthouse.verify import (
    Constraint,
    Violation,
    default_constraints,
    hard_count,
    run_all,
)
from lighthouse.verify.consistency import CrossSlideConsistency
from lighthouse.verify.faithfulness import SourceFaithfulness
from lighthouse.verify.grounding import AssumptionsFlagged, Grounding
from lighthouse.verify.numeric import NumericConsistency
from lighthouse.verify.structure import OrphanSlides, PromisePayoff, RequiredStructure

Step = Callable[[DeckIR], DeckIR]
Critic = Callable[..., list[Violation]]  # (ir, phase_name, prior_findings) -> findings
Reviser = Callable[[DeckIR, list[Violation]], DeckIR]


def _vio(v: Violation) -> dict:
    return {"constraint": v.constraint, "severity": v.severity, "location": v.location,
            "message": v.message, "suggested_fix": v.suggested_fix}


def _location_slide(ir: DeckIR, location: str) -> int | None:
    """Best-effort slide for a violation's location -- a node id, or a claim id attached to a
    node. Composite/deck-level locations return None (not tied to a single slide)."""
    for n in ir.nodes:
        if n.id == location:
            return n.slide
    for n in ir.nodes:
        if location in n.claim_ids:
            return n.slide
    return None


@dataclass
class Phase:
    name: str
    steps: list[Step]
    # constraints used at this phase's checkpoint AND per-delta. None => the full gate;
    # [] => no formal constraints (the checkpoint relies on the critic alone, e.g. intake).
    constraints: list[Constraint] | None = field(default_factory=list)
    checkpoint_per_step: bool = False  # Detail phase closes (and gates) one slide at a time


@dataclass
class TraceEntry:
    phase: str
    event: Literal["delta", "checkpoint", "fix", "escalate", "polish"]
    hard: int
    detail: str = ""


@dataclass
class PhaseResult:
    phase: str
    status: Literal["passed", "escalated"]
    fix_iterations: int
    blocking: list[Violation]


@dataclass
class RunResult:
    ir: DeckIR
    status: Literal["completed", "escalated"]
    phase_results: list[PhaseResult]
    trace: list[TraceEntry]


class Orchestrator:
    def __init__(
        self,
        phases: list[Phase],
        reviser: Reviser,
        critic: Critic | None = None,
        judge: Judge | None = None,
        max_fix_iterations: int = 5,
        max_polish_iterations: int = 5,
        plateau_patience: int = 2,
        plateau_epsilon: float = 0.01,
        observer: Callable[[dict], None] | None = None,
        decide: Callable[[str, list[dict]], str] | None = None,
    ):
        self.phases = phases
        self.reviser = reviser
        self.critic = critic
        self.judge = judge
        self.max_fix_iterations = max_fix_iterations
        self.max_polish_iterations = max_polish_iterations
        self.plateau_patience = plateau_patience
        self.plateau_epsilon = plateau_epsilon
        self.observer = observer
        # consulted when a checkpoint's repair budget is exhausted; returns
        # "continue" (accept unresolved & proceed) | "retry" (grant more attempts) | "stop"
        self.decide = decide

    def _emit(self, event_type: str, phase: str, ir: DeckIR, **payload) -> None:
        """Stream a structured event (with an IR snapshot) to an observer, if attached.
        Used by the live UI; a no-op when no observer is set."""
        if self.observer is not None:
            self.observer({"type": event_type, "phase": phase, "ir": ir.model_dump(), **payload})

    def run(self, ir: DeckIR) -> RunResult:
        trace: list[TraceEntry] = []
        results: list[PhaseResult] = []

        for phase in self.phases:
            self._emit("phase_start", phase.name, ir)
            for idx, step in enumerate(phase.steps):
                ir = step(ir)
                violations = run_all(ir, phase.constraints)
                trace.append(
                    TraceEntry(phase.name, "delta", hard_count(violations),
                               f"step produced {len(violations)} violation(s)")
                )
                self._emit("delta", phase.name, ir, violations=[_vio(v) for v in violations])
                if phase.checkpoint_per_step:  # one step per slide -> critique that slide only
                    result, ir = self._checkpoint(phase, ir, trace, focus_slide=idx + 1)
                    results.append(result)
                    if result.status == "escalated":
                        self._emit("run_done", phase.name, ir, status="escalated")
                        return RunResult(ir, "escalated", results, trace)

            if not phase.checkpoint_per_step:
                result, ir = self._checkpoint(phase, ir, trace)
                results.append(result)
                if result.status == "escalated":
                    self._emit("run_done", phase.name, ir, status="escalated")
                    return RunResult(ir, "escalated", results, trace)

        ir = self._polish(ir, trace)  # hand the clean deck to the judge for the last mile
        self._emit("run_done", "finalize", ir, status="completed")
        return RunResult(ir, "completed", results, trace)

    def _checkpoint(
        self, phase: Phase, ir: DeckIR, trace: list[TraceEntry], focus_slide: int | None = None
    ) -> tuple[PhaseResult, DeckIR]:
        active = phase.constraints if phase.constraints is not None else default_constraints()
        check_names = [c.name for c in active]
        prior: list[Violation] = []  # carried to the critic so it confirms/clears, not re-invents
        budget, i = self.max_fix_iterations, 0
        while True:
            gate = run_all(ir, phase.constraints)
            if focus_slide is not None:  # detail: a per-slide checkpoint blocks only on its own
                gate = [v for v in gate if _location_slide(ir, v.location) == focus_slide]
                # slide's issues; other slides' (and deck-level) violations are handled at their
                # own slide's checkpoint or by the whole-deck finalize gate.
            if not self.critic:
                findings = []
            elif focus_slide is not None:  # detail phase: scope critique to the current slide
                findings = self.critic(ir, phase.name, prior, focus_slide=focus_slide)
            else:
                findings = self.critic(ir, phase.name, prior)
            prior = findings
            blocking = [v for v in gate + findings if v.severity == "hard"]
            trace.append(
                TraceEntry(phase.name, "checkpoint", len(blocking),
                           f"{len(gate)} gate + {len(findings)} critique finding(s)")
            )
            scope = {c.name: (c.targets(ir) if hasattr(c, "targets") else []) for c in active}
            self._emit("checkpoint", phase.name, ir, attempt=i, checks=check_names, scope=scope,
                       slide=focus_slide, gate=[_vio(v) for v in gate], findings=[_vio(v) for v in findings])
            if not blocking:
                return PhaseResult(phase.name, "passed", i, []), ir
            if i >= budget:  # repair budget exhausted -> ask what to do (defaults to stopping)
                decision = self.decide(phase.name, [_vio(v) for v in blocking]) if self.decide else "stop"
                if decision == "continue":  # accept the unresolved findings as advisory, proceed
                    trace.append(TraceEntry(phase.name, "fix", 0,
                                            f"accepted {len(blocking)} unresolved finding(s)"))
                    return PhaseResult(phase.name, "passed", i, blocking), ir
                if decision == "retry":  # grant another batch of attempts
                    budget += self.max_fix_iterations
                else:  # stop -> escalate
                    trace.append(TraceEntry(phase.name, "escalate", len(blocking), "fix budget exhausted"))
                    self._emit("escalate", phase.name, ir, blocking=[_vio(v) for v in blocking])
                    return PhaseResult(phase.name, "escalated", i, blocking), ir
            ir = self.reviser(ir, blocking)
            trace.append(TraceEntry(phase.name, "fix", 0, f"revised {len(blocking)} blocker(s)"))
            self._emit("fix", phase.name, ir, fixed=[_vio(v) for v in blocking])
            i += 1

    def _polish(self, ir: DeckIR, trace: list[TraceEntry]) -> DeckIR:
        """Finalize handoff: the phases made the deck defect-free; the judge now drives quality.
        Apply critique improvements, but KEEP an edit only if it RAISES the judge score and does
        not regress the formal gate -- so polish climbs the gradient and never ships a deck worse
        than it started. Stop when an edit can't beat the current score (diminishing returns)."""
        if self.judge is None:
            return ir
        score = self.judge.score(ir)
        for _ in range(self.max_polish_iterations):
            findings = self.critic(ir, "finalize") if self.critic else []
            if not findings:
                self._emit("polish", "finalize", ir, judge=score, kept=False, reason="no further findings")
                break
            before = hard_count(run_all(ir))  # the deck may enter polish with waived hard violations
            candidate = self.reviser(ir, findings)
            if hard_count(run_all(candidate)) > before:  # discard edits that make the gate WORSE
                self._emit("polish", "finalize", ir, judge=score, kept=False,
                           reason="edit discarded — would regress the formal gate")
                break
            cand_score = self.judge.score(candidate)
            if cand_score <= score + self.plateau_epsilon:  # no real quality gain -> keep the better deck
                self._emit("polish", "finalize", ir, judge=score, kept=False,
                           reason=f"edit discarded — judge {cand_score:.2f} did not beat {score:.2f}")
                break
            ir, score = candidate, cand_score
            trace.append(TraceEntry("finalize", "polish", 0, f"judge={score:.2f}"))
            self._emit("polish", "finalize", ir, judge=score, kept=True, reason="improvement kept")
        return ir


# --- Standard finance process template -----------------------------------------------
# (name, constraint scope, checkpoint_per_step). Steps are attached per run.
FINANCE_PHASE_SPEC: list[tuple[str, list[Constraint] | None, bool]] = [
    ("intake", [], False),  # critic-only: is the brief complete & answerable?
    ("structure", [RequiredStructure(), PromisePayoff(), OrphanSlides()], False),
    ("expand", [NumericConsistency(), Grounding(), SourceFaithfulness(),
                AssumptionsFlagged(), CrossSlideConsistency()], False),
    ("detail", None, True),  # full gate per closed slide -> guards earlier work
    ("finalize", None, False),  # full gate, whole deck
]


def build_finance_phases(steps_by_phase: dict[str, list[Step]]) -> list[Phase]:
    """Attach concrete steps to the standard finance process."""
    return [
        Phase(name, steps_by_phase.get(name, []), constraints, per_step)
        for name, constraints, per_step in FINANCE_PHASE_SPEC
    ]
