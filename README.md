# Lighthouse

An agentic harness that produces high-quality financial presentations by treating a deck
as **code to be verified**, not prose to be generated.

## The idea

Standard one-shot LLM generation fails on 20-page finance decks for mechanical reasons:
no measurable quality target, hallucinated numbers, coherence decay, no critique loop.
Lighthouse lowers the deck into a typed **intermediate representation (IR)** and expresses
quality as **constraints over the IR** — so "is this deck good?" (unverifiable) becomes
"does it pass the gate?" (deterministic). That gate gives an autonomous loop a gradient to
descend and an honest stopping condition, which is what lets it "work as long as it needs."

**IR-first, not prose-first:** the structured layer is the source of truth; prose and charts
are *rendered from* a verified ledger. Slide 3 and slide 14 cannot disagree by construction.

## Pipeline

```
brief + data → research → COMPOSE the whole deck → enrich → IR (claims ledger + argument graph)
            → VERIFY (formal gate) + repair → finalize (judge polish) → render
```

The deck is **composed whole in one pass** — titles, bullets, and grounded figures together —
so the narrative coheres by construction; the draft is then lowered into the IR and *verified*.

- **Formal gate** (`lighthouse/verify/`): numeric identities, Z3 cross-slide contradiction
  (returns the minimal conflict set), grounding, **source faithfulness** (each value must
  appear in its cited span), and structural/narrative checks (required sections,
  promise/payoff, orphan slides).
- **Repair & soft judge** (`lighthouse/agent/`, `lighthouse/loop/`): the reviser turns each
  violation into a located patch; the run terminates only on *hard==0 AND judge plateau AND
  budget*. The judge scores the un-formalizable layer (narrative quality) — the gate is
  necessary, not sufficient.
- **Render** (`lighthouse/render/`): the verified IR is projected to `SlideSpec`s, then a
  PptxGenJS (Node) backend styles them into a themed deck; every figure is pulled from the
  ledger by claim id, so the renderer never restates a number.
- **Research** (`lighthouse/research/`): a `SourceIndex` and a pluggable `ResearchProvider`
  (default: Anthropic web search). Research informs the structure and fills the plan's
  information needs; user data stays authoritative and web results complement it. Every
  researched figure lands in the index with provenance and is checked by the gate.

## Run it

```bash
python -m venv .venv && .venv/bin/pip install -e ".[dev]"
npm install   # rendering uses the PptxGenJS (Node) backend; needs Node 18+

# verify a clean deck and render it  (deterministic, no API key)
python -m lighthouse.cli --ir examples/acme_deck.json --out deck.pptx

# seed a contradiction and watch the gate catch it (and refuse to render)
python -m lighthouse.cli --ir examples/acme_deck.json --inject contradiction

pytest                                 # full suite
python -m tests.eval.ablation          # headline metric: 6/6 defects caught, 0 baseline, 0 FPs
```

To generate a deck from a brief via the full agent process, set your key
(`cp .env.example .env` and fill it in, or `export ANTHROPIC_API_KEY=...`):

```bash
# researches the web by default to inform structure and fill information gaps
python -m lighthouse.cli --brief examples/ev_brief.md --slides 20 --out deck.pptx

# ...or ground only in your own data, no web research:
python -m lighthouse.cli --brief examples/acme_brief.md --data examples/acme_data.txt \
    --slides 20 --no-research --out deck.pptx
```

## Live UI

Watch the agents work in real time — research results, the deck structure as it's built,
the formal-gate results, critic feedback, and the claims ledger — over a WebSocket.

```bash
.venv/bin/pip install --only-binary=:all: fastapi "uvicorn[standard]"
.venv/bin/python -m uvicorn lighthouse.ui.server:app   # open http://127.0.0.1:8000
```

Tick **demo** in the page to replay a run offline (no API key); untick it to run live
against the API. A **model dropdown** (Opus / Sonnet / Haiku) lets you run on a lighter,
cheaper model while testing. The engine streams structured events via
`Orchestrator(observer=...)`; the page renders the phase timeline, an argument-graph
diagram, per-constraint gate results, critic findings, the ledger, and research sources as
they arrive. Every run is also persisted as a chronological JSONL log under `runs/`.

The CLI streams the same chronological log to the console, and `--log run.jsonl` persists it:

```bash
python -m lighthouse.cli --brief examples/ev_brief.md --slides 6 --log run.jsonl --out deck.pptx
```

## Agent process

The agent doesn't free-run. `lighthouse/agent/` drives a predictable state machine —
research → compose → enrich → verify → finalize. The deck is **composed whole** in one
pass (so the narrative coheres by construction), then **verified**: the full formal gate
runs over the whole deck at the `verify` checkpoint and a critique-and-fix loop repairs
what fails. No phase is left with open hard violations; on non-convergence the agent
**escalates** with the exact blockers instead of guessing. `finalize` tightens any
over-long lines and runs a judge-driven polish loop that keeps only edits that raise the
score without regressing the gate. Full rules in [`docs/AGENT_PROCESS.md`](docs/AGENT_PROCESS.md).

```python
from lighthouse.agent import Orchestrator, LLMReviser, LLMCritic, build_finance_phases
from lighthouse.derive import finance_steps
from lighthouse.llm import LLMClient
from lighthouse.research import AnthropicWebSearchProvider
from lighthouse.ir import DeckIR

llm = LLMClient()  # needs ANTHROPIC_API_KEY
steps = finance_steps(llm, AnthropicWebSearchProvider(llm), brief, data, n_slides=20)
result = Orchestrator(build_finance_phases(steps), LLMReviser(llm), LLMCritic(llm)).run(DeckIR(title="Investment Memo"))
```

## Status

End-to-end and tested (90 tests). The full pipeline — generate (`derive`) → orchestrate
(`agent`) → gate (`verify`) → repair (`LLMReviser`) / critique (`LLMCritic`) → render —
is built. Every LLM-touching component injects its model call, so the production logic
(IR construction, patch application, parsing, orchestration) is verified offline with a
fake client; a live run just supplies a real `LLMClient` (`ANTHROPIC_API_KEY`).
