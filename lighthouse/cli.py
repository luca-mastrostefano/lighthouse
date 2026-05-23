"""Command-line entry point.

Verify/render an existing IR (deterministic, no API key):
    python -m lighthouse.cli --ir examples/acme_deck.json --out deck.pptx
    python -m lighthouse.cli --ir examples/acme_deck.json --inject contradiction

Generate a deck from a brief via the full agent process (needs ANTHROPIC_API_KEY):
    python -m lighthouse.cli --brief brief.md --data data.txt --slides 20 --out deck.pptx
"""

from __future__ import annotations

import argparse
import sys
from collections import Counter

from lighthouse.ir import Claim, DeckIR, SourceRef
from lighthouse.render import render_pptx
from lighthouse.verify import hard_count, run_all


def _inject(ir: DeckIR, defect: str) -> DeckIR:
    if defect == "contradiction":
        ir.claims.append(
            Claim(
                id="rev_fy24_alt", metric="revenue", entity="AcmeCo", period="FY2024",
                value=139_000_000, unit="EUR",
                source_ref=SourceRef(source_id="appendix", span="139M", kind="user_doc"),
            )
        )
    elif defect == "numeric":
        ir.claim("rev_growth_fy24").value = 0.12
    return ir


def _verify(args) -> int:
    ir = DeckIR.model_validate_json(open(args.ir).read())
    if args.inject:
        ir = _inject(ir, args.inject)

    violations = run_all(ir)
    print(f"Verifying '{ir.title}' -> {len(violations)} violation(s), "
          f"{hard_count(violations)} hard\n")
    for v in violations:
        print(f"  [{v.severity}] {v.constraint} @ {v.location}: {v.message}")
        if v.suggested_fix:
            print(f"        fix: {v.suggested_fix}")

    if hard_count(violations) > 0:
        print("\nGate FAILED: deck has hard violations; not rendering.")
        return 1

    print("\nGate PASSED.")
    if args.out:
        render_pptx(ir, args.out)
        print(f"Rendered {args.out}")
    return 0


def _generate(args) -> int:
    # imported lazily so verify-mode never needs the LLM stack or an API key
    from lighthouse.agent import LLMCritic, LLMReviser, Orchestrator, build_finance_phases
    from lighthouse.derive import finance_steps
    from lighthouse.llm import LLMClient
    from lighthouse.loop.judge import LLMJudge
    from lighthouse.research import AnthropicWebSearchProvider, NullResearchProvider

    brief = open(args.brief).read()
    data = open(args.data).read() if args.data else ""

    llm = LLMClient()
    if not llm.has_credentials:
        print("ANTHROPIC_API_KEY is not set. Add it to a .env file (see .env.example) "
              "or export it in your shell.")
        return 1
    from lighthouse.runlog import console_logger, fan_out, jsonl_logger

    provider = NullResearchProvider() if args.no_research else AnthropicWebSearchProvider(llm)
    observer = fan_out(console_logger(), jsonl_logger(args.log) if args.log else None)
    # --slides is the TOTAL count; the renderer adds a cover, so plan one fewer content slide
    steps = finance_steps(llm, provider, brief, data, n_slides=max(2, args.slides - 1), observer=observer)
    orchestrator = Orchestrator(
        build_finance_phases(steps),
        reviser=LLMReviser(llm),
        critic=LLMCritic(llm),
        judge=LLMJudge(llm),
        max_fix_iterations=args.max_fix,
        observer=observer,
    )
    from anthropic import APIError

    try:
        res = orchestrator.run(DeckIR(title=args.title))
    except APIError as e:
        print(f"\nGeneration aborted on an API error: {e}")
        print("Often transient (e.g. 529 Overloaded) -- retry shortly, or use --no-research "
              "to cut the number of calls.")
        return 2

    counts = Counter(e.event for e in res.trace)
    print(f"Process {res.status} | " + " ".join(f"{k}={v}" for k, v in sorted(counts.items())))
    for p in res.phase_results:
        print(f"  [{p.status:9}] {p.phase} (fixes={p.fix_iterations})")

    if res.status == "escalated":
        print("\nEscalated -- unresolved blockers:")
        for v in res.phase_results[-1].blocking:
            print(f"  [{v.severity}] {v.constraint} @ {v.location}: {v.message}")
        return 1

    if args.out:
        render_pptx(res.ir, args.out)
        observer({"type": "rendered", "filename": args.out, "status": res.status})
        print(f"\nRendered {args.out}")
    return 0


def main(argv: list[str] | None = None) -> int:
    p = argparse.ArgumentParser(prog="lighthouse")
    p.add_argument("--out", help="render a .pptx to this path (only if the deck is clean)")
    # verify mode
    p.add_argument("--ir", default="examples/acme_deck.json", help="path to a DeckIR JSON")
    p.add_argument("--inject", choices=["contradiction", "numeric"], help="seed a defect")
    # generate mode (presence of --brief switches modes)
    p.add_argument("--brief", help="path to a brief; runs the LLM agent process")
    p.add_argument("--data", help="path to source data for grounding")
    p.add_argument("--slides", type=int, default=20, help="target slide count")
    p.add_argument("--title", default="Investment Memo", help="deck title")
    p.add_argument("--no-research", action="store_true", help="skip web research (user data only)")
    p.add_argument("--max-fix", type=int, default=8, help="repair attempts per checkpoint")
    p.add_argument("--log", help="write a chronological JSONL event log to this path")
    args = p.parse_args(argv)

    return _generate(args) if args.brief else _verify(args)


if __name__ == "__main__":
    sys.exit(main())
