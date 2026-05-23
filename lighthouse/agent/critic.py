"""LLM-backed critic: score the un-formalizable layer and emit findings as Violations.

The critic handles what the formal gate cannot see -- clarity, flow, redundancy, whether
a slide is on-message. Findings come back as `Violation`s so the orchestrator treats an
editorial issue like a formal one.

Severity discipline is what keeps the loop from deadlocking: `hard` is reserved for
objective errors (those block a phase and route to the reviser), while subjective quality
notes are `warn` -- they don't block, but they still drive the finalize polish loop, so the
feedback improves the deck without holding it hostage to an opinion.
"""

from __future__ import annotations

from lighthouse.ir import DeckIR
from lighthouse.llm import LLMClient
from lighthouse.verify import Severity, Violation

_VALID: set[Severity] = {"hard", "warn", "style"}

CRITIC_SYSTEM = """You are a managing director reviewing an investment deck at the
'{phase}' stage. Classify each finding's severity strictly:
  - "hard": ONLY an objective narrative error a gate cannot catch -- an internal LOGICAL
    contradiction within the argument, or a missing required element.
  - "warn": quality and editorial improvements -- sharper framing, emphasis, a point that
    belongs in a different section, ordering, redundancy, tone. These are NOT blockers.
  - "style": minor wording polish.
Do NOT mark subjective framing or organization opinions as "hard"; when in doubt use "warn".

Every figure in this deck is grounded and arithmetic-checked by a separate FORMAL GATE. Do
NOT raise findings about whether a number is sourced, verifiable, or numerically correct, and
do NOT recompute arithmetic -- that is the gate's job, not yours. Judge only what a gate
cannot see: clarity, flow, redundancy, on-message-ness, and logical contradictions.
Slide TITLES are finalized separately and are not yours to change -- do NOT raise findings
about a title's wording; critique the bullets and the argument beneath it.

At the 'structure' stage you are reviewing an OUTLINE whose figures are placeholders that
get researched and grounded later -- do NOT raise 'hard' findings about specific numbers,
arithmetic, or "unsupported" figures here; use 'warn'. Reserve 'hard' at this stage for
genuine structural faults (no clear thesis, a missing/duplicate section, a recommendation
that doesn't follow from the sections). Numbers are verified later by the formal gate and
the final-stage critique."""

FINDINGS_SCHEMA = {
    "type": "object",
    "properties": {"findings": {"type": "array", "items": {"type": "object", "properties": {
        "severity": {"type": "string"}, "location": {"type": "string"},
        "message": {"type": "string"}, "suggested_fix": {"type": "string"},
    }, "required": ["severity", "location", "message"]}}},
    "required": ["findings"],
}


class LLMCritic:
    def __init__(self, llm: LLMClient | None = None, max_new: int = 2):
        self.llm = llm or LLMClient()
        self.max_new = max_new  # genuinely-new findings allowed per follow-up pass (convergence dial)

    def __call__(self, ir: DeckIR, phase_name: str,
                 prior: list[Violation] | None = None,
                 focus_slide: int | None = None) -> list[Violation]:
        if not ir.nodes:
            return []  # nothing drafted yet (e.g. intake) -- nothing to critique
        # In the detail phase we close one slide at a time: critique ONLY that slide, so the
        # loop doesn't keep re-flagging unrelated slides' issues at every checkpoint. Whole-deck
        # coherence is the finalize critic's job.
        nodes, focus_note = ir.nodes, ""
        if focus_slide is not None:
            nodes = [n for n in ir.nodes if n.slide == focus_slide]
            if not nodes:
                return []  # nothing on this slide -- nothing to critique
            thesis = next((n for n in ir.nodes if n.kind == "thesis"), None)
            ctx = f"DECK THESIS (context only, do not critique): {thesis.text}\n\n" if thesis else ""
            focus_note = (f"{ctx}You are reviewing ONLY slide {focus_slide}. Raise findings strictly "
                          f"about the content below; other slides and overall deck structure are "
                          f"reviewed separately, so do NOT raise findings about them here.\n\n")
        outline = "\n".join(f"[{n.id} | slide {n.slide}] {n.kind}: {n.text}" for n in nodes)
        user = focus_note + outline
        prior_hard = [p for p in (prior or []) if p.severity == "hard"]
        if prior_hard:  # keep the loop converging: re-check prior issues rather than invent nits
            listed = "\n".join(f"- @ {p.location}: {p.message}" for p in prior_hard)
            add = (f"Add at most {self.max_new} genuinely new, important contradictions, not minor nits."
                   if self.max_new > 0 else "Do NOT add any new findings; only re-check the prior ones.")
            user = (f"{focus_note}{outline}\n\nPREVIOUSLY RAISED — re-check each and KEEP it only if it "
                    f"still applies (drop if the latest text resolves it). If it still applies, repeat "
                    f"it with the SAME location and message text verbatim — do NOT rephrase, so it can "
                    f"be tracked as the same issue. {add}\n{listed}")
        # whole-deck review (esp. at finalize) can list many findings -- give the tool room
        data = self.llm.complete_tool(CRITIC_SYSTEM.format(phase=phase_name), user, FINDINGS_SCHEMA,
                                      max_tokens=8192)
        raw = data.get("findings", []) if isinstance(data, dict) else []
        findings: list[Violation] = []
        for f in raw if isinstance(raw, list) else []:
            if not isinstance(f, dict):  # tolerate a malformed finding (e.g. a bare string)
                continue
            severity = f.get("severity", "warn")
            findings.append(
                Violation(
                    constraint="critique",
                    severity=severity if severity in _VALID else "warn",
                    location=f.get("location", "deck"),
                    message=f.get("message", ""),
                    suggested_fix=f.get("suggested_fix", ""),
                )
            )
        return findings
