"""Verification for the LLM seam: patch application, critique parsing, and the closed
loop running through LLM-shaped (mocked) components."""

from lighthouse.agent import LLMCritic, LLMReviser, Orchestrator, Phase, apply_patch
from lighthouse.agent.reviser import _relevant
from lighthouse.ir import DeckIR
from lighthouse.llm.client import extract_json
from lighthouse.loop import LoopController
from lighthouse.verify import hard_count, run_all
from tests.fixtures.fake_llm import FakeLLM
from tests.fixtures.gold import build_gold_deck


def test_extract_json_tolerates_fences_and_prose():
    assert extract_json('```json\n{"a": 1}\n```') == {"a": 1}
    assert extract_json('Sure! {"a": 1} done.') == {"a": 1}


def test_extract_json_rejects_non_objects():
    import pytest

    for bad in ['"just a string"', "[1, 2, 3]", "42", "no json here"]:
        with pytest.raises(ValueError):  # not a dict -> raise so callers never .get a str
            extract_json(bad)


def test_research_provider_tolerates_unparseable_response():
    from lighthouse.research import AnthropicWebSearchProvider
    # the model returns a bare string instead of {"documents": [...]} -> no docs, no crash
    assert AnthropicWebSearchProvider(FakeLLM(['"no data found"'])).search("q") == []


def test_complete_json_retries_then_succeeds():
    from lighthouse.llm import LLMClient

    client = LLMClient(api_key="test")
    replies, prompts = ["totally not json", '{"ok": true}'], []

    def fake_complete(system, user, max_tokens=2048, tools=None):
        prompts.append(user)
        return replies[len(prompts) - 1]

    client.complete = fake_complete
    assert client.complete_json("sys", "do it") == {"ok": True}
    assert len(prompts) == 2
    assert "valid JSON" in prompts[1]  # the corrective re-prompt fed the error back


def test_complete_json_raises_after_exhausting_retries():
    import pytest

    from lighthouse.llm import LLMClient

    client = LLMClient(api_key="test")
    client.complete = lambda system, user, max_tokens=2048, tools=None: "still not json"
    with pytest.raises(ValueError, match="no valid JSON after 2 attempts"):
        client.complete_json("sys", "do it", retries=1)


def test_apply_patch_sets_values_and_drops_claims():
    deck = build_gold_deck()
    patched = apply_patch(deck, {"set_values": {"rev_growth_fy24": 0.0667}, "drop_claims": ["rev_fy23"]})
    assert patched.claim("rev_growth_fy24").value == 0.0667
    assert "rev_fy23" not in [c.id for c in patched.claims]
    assert "rev_fy23" not in patched.node("pt_revenue").claim_ids  # reference cleaned up


def test_reviser_only_sends_relevant_context():
    deck = build_gold_deck()
    deck.claim("rev_growth_fy24").value = 0.12
    ctx = _relevant(deck, run_all(deck))
    assert {c["id"] for c in ctx["claims"]} == {"rev_growth_fy24"}  # not the whole ledger
    assert ctx["edges"]  # full outline included so structural fixes have context


def test_apply_patch_never_rewrites_a_locked_title():
    deck = build_gold_deck()
    deck.node("thesis").locked = True  # finalized title (set by narration)
    original = deck.node("thesis").text
    patched = apply_patch(deck, {"set_text": {"thesis": "Reviser-mangled title", "pt_revenue": "ok"}})
    assert patched.node("thesis").text == original          # locked title preserved
    assert patched.node("pt_revenue").text == "ok"          # unlocked node still editable


def test_apply_patch_adds_edge_to_fix_unsupported_recommendation():
    deck = build_gold_deck()
    deck.edges = [e for e in deck.edges if e.dst != "rec"]  # recommendation now unsupported
    assert any(v.constraint == "promise_payoff" for v in run_all(deck))

    patched = apply_patch(deck, {"add_edges": [{"src": "pt_revenue", "dst": "rec", "relation": "supports"}]})
    assert not [v for v in run_all(patched) if v.constraint == "promise_payoff"]


def test_apply_patch_retypes_node_to_fix_missing_recommendation():
    deck = build_gold_deck()
    deck.node("rec").kind = "section"  # recommendation prose mislabeled as a section
    assert any(v.constraint == "required_structure" for v in run_all(deck))

    patched = apply_patch(deck, {"set_kind": {"rec": "recommendation"}})
    assert not [v for v in run_all(patched) if v.constraint == "required_structure"]


def test_apply_patch_ignores_invalid_kind():
    deck = build_gold_deck()
    patched = apply_patch(deck, {"set_kind": {"rec": "bogus_kind"}})
    assert patched.node("rec").kind == "recommendation"  # unchanged; invalid kind rejected


def test_patch_tolerates_wrong_typed_fields():
    from lighthouse.agent.reviser import summarize_patch
    bad = {"set_values": "rev_fy24=999", "set_text": "x", "add_nodes": "nope", "drop_claims": "abc"}
    assert summarize_patch(bad) == []                  # no .items()/iteration crash
    patched = apply_patch(build_gold_deck(), bad)      # applies nothing, doesn't raise
    assert patched.claim("rev_fy24").value == 128_000_000


def test_apply_patch_skips_malformed_entries_without_crashing():
    deck = build_gold_deck()
    patched = apply_patch(deck, {"add_nodes": [
        {"id": "x"},                                         # missing kind/text -> invalid
        "not-a-dict",                                        # wrong type
        {"id": "y", "kind": "point", "text": "ok", "slide": 9},  # valid
    ], "set_values": {"rev_fy24": "not-a-number"}})          # bad value -> ignored
    ids = [n.id for n in patched.nodes]
    assert "y" in ids and "x" not in ids                     # valid added, malformed skipped
    assert patched.claim("rev_fy24").value == 128_000_000    # unchanged by the bad set_values


def test_apply_patch_drops_node_and_its_edges():
    deck = build_gold_deck()
    patched = apply_patch(deck, {"drop_nodes": ["pt_revenue"]})
    assert "pt_revenue" not in [n.id for n in patched.nodes]
    assert all(e.src != "pt_revenue" and e.dst != "pt_revenue" for e in patched.edges)


def test_reviser_emits_patch_ops_for_the_ui():
    deck = build_gold_deck()
    deck.claim("rev_growth_fy24").value = 0.12
    events = []
    reviser = LLMReviser(FakeLLM([{"set_values": {"rev_growth_fy24": 0.0667}}]), observer=events.append)
    reviser(deck, run_all(deck))
    patch = next(e for e in events if e["type"] == "patch")
    assert patch["ops"] == [{"op": "set_values", "target": "rev_growth_fy24", "detail": "0.0667"}]


def test_loop_converges_via_llm_reviser():
    deck = build_gold_deck()
    deck.claim("rev_growth_fy24").value = 0.12  # numeric defect
    fake = FakeLLM([{"set_values": {"rev_growth_fy24": 0.0667}}])

    result = LoopController(LLMReviser(fake)).run(deck)
    assert result.status == "converged"
    assert hard_count(result.final_violations) == 0
    assert len(fake.calls) == 1  # one targeted repair


def test_judge_clamps_score_to_unit_interval():
    from lighthouse.loop.judge import LLMJudge

    assert LLMJudge(FakeLLM([{"score": 1.7, "rationale": "too generous"}])).score(build_gold_deck()) == 1.0
    assert LLMJudge(FakeLLM([{"score": -0.5, "rationale": "x"}])).score(build_gold_deck()) == 0.0
    assert LLMJudge(FakeLLM([{"score": 0.62, "rationale": "x"}])).score(build_gold_deck()) == 0.62


def test_critic_and_judge_skip_empty_deck_without_calling_llm():
    from lighthouse.loop.judge import LLMJudge

    fake = FakeLLM([])  # would raise IndexError if any LLM call were attempted
    assert LLMCritic(fake)(DeckIR(title="x"), "intake") == []
    assert LLMJudge(fake).score(DeckIR(title="x")) == 0.0
    assert fake.calls == []


def test_critic_focus_slide_scopes_prompt_to_one_slide():
    # detail-phase critique should only see the focused slide's nodes, not the whole deck
    fake = FakeLLM([{"findings": []}])
    LLMCritic(fake)(build_gold_deck(), "detail", focus_slide=3)
    _, user = fake.calls[0]
    assert "ONLY slide 3" in user
    assert "pt_revenue" in user                 # the slide-3 node is present
    assert "sec_risks" not in user and "rec" not in user  # other slides excluded


def test_critic_focus_slide_with_no_nodes_skips_llm():
    fake = FakeLLM([])  # would IndexError if the LLM were called
    assert LLMCritic(fake)(build_gold_deck(), "detail", focus_slide=99) == []
    assert fake.calls == []


def test_complete_tool_doubles_budget_and_retries_on_truncation():
    from lighthouse.llm import LLMClient

    class _Trunc:  # output didn't fit
        stop_reason, content = "max_tokens", []

    class _Tool:
        type, input = "tool_use", {"ok": True}

    class _Good:
        stop_reason, content = "end_turn", [_Tool()]

    seq, budgets = [_Trunc(), _Good()], []

    class _Stream:  # complete_tool streams: `with messages.stream(...) as s: s.get_final_message()`
        def __init__(self, resp): self._resp = resp
        def __enter__(self): return self
        def __exit__(self, *a): return False
        def get_final_message(self): return self._resp

    def stream(**kw):
        budgets.append(kw["max_tokens"])
        return _Stream(seq[len(budgets) - 1])

    client = LLMClient(api_key="test")
    client._ensure_client = lambda: type("C", (), {"messages": type("M", (), {"stream": staticmethod(stream)})()})()
    assert client.complete_tool("s", "u", {"type": "object"}, max_tokens=4096) == {"ok": True}
    assert budgets == [4096, 8192]  # doubled after the first truncation, then succeeded


def test_complete_tool_raises_if_still_truncated_at_the_cap():
    import pytest

    from lighthouse.llm import LLMClient

    class _Resp:
        stop_reason, content = "max_tokens", []  # always truncated

    class _Stream:
        def __enter__(self): return self
        def __exit__(self, *a): return False
        def get_final_message(self): return _Resp()

    client = LLMClient(api_key="test")
    client._ensure_client = lambda: type("C", (), {
        "messages": type("M", (), {"stream": staticmethod(lambda **kw: _Stream())})()})()
    with pytest.raises(ValueError, match="truncated at max_tokens"):
        client.complete_tool("sys", "user", {"type": "object"})


def test_critic_findings_become_violations():
    fake = FakeLLM([{"findings": [
        {"severity": "hard", "location": "pt_revenue", "message": "buries the lede"},
        {"severity": "bogus", "location": "rec", "message": "weak", "suggested_fix": "sharpen"},
    ]}])
    findings = LLMCritic(fake)(build_gold_deck(), "detail")
    assert [f.constraint for f in findings] == ["critique", "critique"]
    assert findings[0].severity == "hard"
    assert findings[1].severity == "warn"  # invalid severity clamped


def test_critic_tolerates_malformed_findings():
    # the model returns a bare string and a non-list among findings -> skipped, no crash
    fake = FakeLLM([{"findings": [
        "buries the lede",  # a string, not an object
        {"severity": "warn", "location": "rec", "message": "weak"},
    ]}])
    findings = LLMCritic(fake)(build_gold_deck(), "finalize")
    assert [f.location for f in findings] == ["rec"]  # only the well-formed one survives

    assert LLMCritic(FakeLLM([{"findings": "not a list"}]))(build_gold_deck(), "finalize") == []


def test_checkpoint_critic_blocks_then_reviser_clears_it():
    """A hard critique finding blocks the phase; an LLM reviser patch clears it."""
    critic = LLMCritic(FakeLLM([
        {"findings": [{"severity": "hard", "location": "thesis", "message": "thesis is vague"}]},
        {"findings": []},  # satisfied after the fix
    ]))
    reviser = LLMReviser(FakeLLM([{"set_text": {"thesis": "AcmeCo will double EBITDA by FY27."}}]))

    # One critic-only phase whose single step lays down the full (gate-clean) deck.
    phase = Phase(name="review", steps=[lambda ir: build_gold_deck()], constraints=[])
    res = Orchestrator([phase], reviser=reviser, critic=critic).run(DeckIR(title="AcmeCo"))

    assert res.status == "completed"
    assert res.phase_results[0].fix_iterations == 1  # blocked once, fixed, then clean
    assert res.ir.node("thesis").text == "AcmeCo will double EBITDA by FY27."
