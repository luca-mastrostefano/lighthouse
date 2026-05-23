# Agent Operating Procedure

The rules the agent follows to produce a presentation predictably, and how they run
against the formal gate (`lighthouse/verify`). Implemented by `lighthouse/agent/process.py`.

## Why a procedure

A free-running agent is unpredictable and stops at "out of tokens," not "done." This
procedure makes execution a **state machine**: fixed phases, scoped checks after every
action, and a blocking quality gate at every boundary. The agent advances only when the
current phase is verifiably clean, and **escalates** rather than guessing when it can't
get there.

## Two checking cadences

| Cadence | When | Cost | Role |
|---|---|---|---|
| **Per-delta** | after every step (one new node / claim / assumption) | cheap, deterministic | *advisory* — early, localized detection; recorded in the trace |
| **Per-checkpoint** | at each phase boundary; per slide in Detail | LLM critique + gate | *blocking* — repair until clean, or escalate |

This is the core rule: **verify continuously, gate at the seams.** A defect is caught the
instant it is introduced (blame falls on the just-added delta), but the deck is only
*forced* clean at checkpoints, so transient mid-build states (a thesis that is briefly
unsupported) are tolerated, not thrashed on.

## Phases

Each phase has a **scoped** constraint set — you cannot require a thesis during intake.

| Phase | Produces | Checkpoint scope (blocking) | Critique asks |
|---|---|---|---|
| **Intake** | structured brief: objective, audience, key questions, data inventory | critic only | Is the objective crisp? success criteria measurable? data sufficient? |
| **Structure** | argument-graph skeleton (thesis, sections, recommendation, slide map) | `required_structure`, `promise_payoff`, `orphan_slides` | Does it answer the brief and build to the recommendation? redundant? |
| **Expand** | claims ledger filled from grounded data; supporting points | `numeric`, `grounding`, `source_faithfulness`, `assumptions_flagged`, `cross_slide_consistency` | Is the evidence sufficient? any unsupported leaps? |
| **Detail** *(checkpoint per slide)* | prose, figures, notes per slide | **full gate** | Is each slide clear, on-message, non-redundant with neighbors? |
| **Finalize** | whole deck | **full gate**, then soft-judge polish | Does the whole narrative hold end to end? |

After Finalize's gate is clean, the orchestrator hands the deck to a **judge-driven polish
loop** (`Orchestrator._polish`): it keeps applying critique improvements until the soft
judge's score plateaus (diminishing returns) or it runs out of findings/budget. Any polish
edit that would reintroduce a hard violation is discarded, so the deck stays clean. This is
what makes the agent stop at *as good as it'll get*, not merely *defect-free*.

Detail and Finalize run the **full** gate, so any late ledger edit that breaks an
already-closed slide reappears as a violation — closed work is guarded without a bespoke
dependency graph.

## Invariants (always hold)

1. **Grounded-on-insert** — no claim enters the ledger without `source_ref` or `derived_from`.
2. **Verify before the next delta** — every step is followed by its scoped gate.
3. **No dirty boundary** — a phase is never left with open *hard* violations, formal **or**
   critique; both block and are routed to the reviser. Contradictions a deck must not ship
   are exactly the critic's job to catch, so they are enforced, not skipped.
4. **One channel, converging** — critique findings are emitted as `Violation`s alongside
   formal ones and handled identically by the repair loop. The critic is shown its *prior*
   findings each pass, so it confirms/clears them as the reviser fixes (the set converges)
   rather than inventing a fresh list of nits.
5. **Assumptions are visible** — recorded as `source_ref.kind="assumption"`; they pass
   grounding but raise a `warn` (`assumptions_flagged`) so they are never buried.
6. **Bounded autonomy** — each checkpoint has a fix budget; on non-convergence the agent
   escalates with the exact blockers rather than shipping a flawed deck. Resolving subtle
   cross-node contradictions reliably needs a capable critic/reviser model.

## Mapping to code

- `Orchestrator.run(ir)` drives the phases; after each `step` it runs `run_all(ir, scope)`
  (per-delta) and appends a `TraceEntry`.
- `Orchestrator._checkpoint` runs the scoped gate + `critic`, and while hard violations
  remain calls `reviser`, up to `max_fix_iterations`, then escalates.
- `build_finance_phases(steps_by_phase)` attaches concrete steps to `FINANCE_PHASE_SPEC`
  (the standard intake→structure→expand→detail→finalize template above).
- `steps`, `critic`, and `reviser` are injected — deterministic in tests, LLM-backed in
  production. The orchestration logic itself never calls a model.
- `RunResult.trace` is the auditable log: every delta, checkpoint, fix, and escalation.

## Production wiring (not yet built)

- **Steps** → LLM calls that draft structure / derive claims / write slide prose.
- **Critic** → LLM rubric returning findings as `Violation`s.
- **Reviser** → LLM that consumes `Violation.location` + `suggested_fix` to regenerate the
  offending node only.
- **Judge** → LLM rubric scoring narrative quality 0–1; drives the finalize polish loop
  (`Orchestrator(..., judge=LLMJudge(llm))`).
