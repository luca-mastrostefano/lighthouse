# Improvements & Roadmap

Known gaps and next steps, captured during development and the first live runs. None of
these are blockers — the pipeline runs end-to-end (generate → orchestrate → gate → repair
→ judge-polish → render), auto-repairs structural and grounding defects, and escalates
with specific blockers when it can't converge. These are the levers to make it converge
*more often* and model *more* of the deck formally.

## 1. Content-quality convergence

Live runs reach the Detail phase and then escalate on the **critic's** hard findings
(e.g. "bear case is under-stressed"). Two ways forward:

- **Tune for completion.** Raise `max_fix_iterations` and have `LLMCritic` reserve
  `hard` for factual/logical errors, demoting subjective quality notes to `warn` (which
  don't block a phase). Lets a run finish a deck instead of escalating on judgment calls.
- **Calibrate the critic prompt** so severity is consistent run to run (the model is
  currently aggressive with `hard`).

Trade-off: completion vs. strictness. Pick per use case.

## 2. Model quantitative logic in the ledger, not prose (root cause)

The most interesting live escalation was a **probability-weighted math error** in a
slide's prose (bear/base/bull weights that didn't sum to the stated expected return). The
formal gate couldn't catch it because the numbers lived in node text, not the claims
ledger — only the LLM critic saw it, and it's hard to repair there.

**Fix:** push scenario/quant logic into the IR as **derived claims** (via the planner /
claims prompts) so `NumericConsistency` checks it deterministically and the reviser fixes
it with a `set_values` patch. This converts a fuzzy critique into a hard, auto-fixable
constraint — the whole thesis of the project, applied one level deeper.

## 3. Render / round-trip faithfulness (the still-missing half)

`SourceFaithfulness` checks the *extraction* side (claim value ↔ cited span). The
*rendering* side is not built: re-extract claims from the rendered prose and diff against
the ledger, so prose that drifts from its own source of truth ("grew 12%" when the cell is
6.7%) is caught. Closes the last gap between "IR is self-consistent" and "the deck faithfully
reflects the IR." Needs an LLM extractor + a diff constraint.

## 3b. Research: reactive (gap-driven) mode

Web research is built (`lighthouse/research/`) and runs **proactively**: it informs the
structure and fetches the plan's anticipated information needs before claims are extracted.
The natural next step is **reactive** research — when a `Grounding`/`SourceFaithfulness`
violation survives expansion, treat it as a query, search for that specific fact, add it to
the Source Index, and re-ground the claim (a research-aware reviser). This makes the gate's
violations directly drive research. Also wanted: **source quality/recency** signals
(grounding ≠ truth — a cited web figure can still be wrong or stale).

## 4. Constraint-library depth

Only representative numeric/structure rules exist. A real deployment wants more accounting
identities (assets = liabilities + equity, cash-flow ties, segment sums) and a few
GAAP/IFRS checks. Each is a small `Constraint` in the existing shape.

## 5. Robustness hardening

- **Schema-validation retry.** `complete_json` retries on malformed JSON, but a patch with
  a structurally-valid-but-wrong shape (e.g. an `add_nodes` entry missing a field) raises a
  pydantic error mid-run. Wrap patch construction and feed validation errors back like the
  JSON retry.
- **Planner ↔ slide-count alignment.** `finance_steps(..., n_slides)` fixes the number of
  Detail checkpoints up front; it isn't tied to how many slides the planner actually emits.
  Derive the count from the structured IR after the Structure phase.

## 6. Cost / performance

- Per-delta gating runs the full scoped constraint set after every step; for large decks,
  scope it to the changed nodes.
- The `--slides 20` path can drive ~20 critic calls (one per Detail checkpoint). Batch or
  cache where possible. Start runs small (`--slides 3`) to shake out prompt/parse issues.

## Reviser verbs (small gap)

The reviser can add/drop nodes and edges, set text, set values, drop claims — but cannot
**retype** a node (e.g. a `section` node that holds recommendation prose → kind
`recommendation`). It currently has to `add_nodes` a fresh one. A `set_kind` verb would let
it fix the common "no recommendation node" planner mistake directly. Convergence on messy
planner output may also want a higher `max_fix_iterations`.

## Conventions learned (already applied)

- Large structured outputs (planner, claims) use **forced tool-use** (`LLMClient.complete_tool`)
  rather than JSON-in-text; the SDK returns a validated object, eliminating malformed-JSON
  failures. Smaller calls still use `complete_json` (with malformed-JSON retry).
- Parse model output defensively (`.get` with defaults); a missing field becomes a gate
  violation the reviser repairs, not a crash.
- Transient API errors (429 / 5xx / **529 Overloaded** = service-wide, not your quota) are
  retried by the SDK (`max_retries=6`). 529 is transient; it clears on its own.
- Claim `value` is the full number in base units (`128000000`, not `128M`); ratios are
  decimals (`0.0667`). Pinned in `CLAIMS_SYSTEM`.
- `temperature` is not sent (deprecated for `claude-opus-4-7`).
- Run under `.venv` (it has `python-pptx`/`z3`/`anthropic`), not the system interpreter.
