"""A scripted, offline run for the UI demo -- no API key or tokens needed.

Replays a small EV deck through the real engine (orchestrator, gate, research steps), so the
dashboard shows genuine events: research docs, a composed argument graph, gate results, and a
clean completion. Same shape as the test fakes, kept here so the lib has no test deps.
"""

from __future__ import annotations

from lighthouse.research import Document

_DOC = Document(source_id="bnef", kind="live_data", url="https://about.bnef.com",
                title="EV Outlook",
                content="Global passenger EV sales were 17,300,000 units in 2024, projected "
                        "to reach 39,000,000 by 2030 (~14% CAGR).")

# the whole deck, composed in one call (compose-first), grounded against _DOC
_COMPOSE = {"deck_type": "investment memo", "slides": [
    {"title": "Take selective EV exposure", "role": "thesis",
     "bullets": ["The sector is growing quickly.", "But margins are uneven across makers."], "figures": []},
    {"title": "EV demand is accelerating", "role": "point",
     "bullets": ["Adoption is broadening across regions and segments."],
     "figures": [{"metric": "ev_units", "entity": "global", "period": "2024", "value": 17_300_000,
                  "unit": "units", "source_id": "bnef", "source_span": "17,300,000 units in 2024"}]},
    {"title": "Supply-chain risks concentrate in China", "role": "section",
     "bullets": ["Battery supply is concentrated in a few players."], "figures": []},
    {"title": "Take risk-managed EV exposure", "role": "recommendation",
     "bullets": ["Favor scaled, cost-advantaged manufacturers."], "figures": []},
]}

_RESEARCH = [
    {"queries": ["global EV market size and growth"]},      # seed research
    {"queries": ["EV unit sales 2024 and 2030 forecast"]},  # enrich research
]


class _DemoLLM:
    def __init__(self):
        self._research = list(_RESEARCH)

    has_credentials = True

    def complete_json(self, system, user, max_tokens=2048, retries=2, tools=None):
        return self._research.pop(0)

    def complete_tool(self, system, user, schema, tool_name="emit", max_tokens=4096):
        return _COMPOSE  # the canned deck, idempotent under a corrective re-compose


class _DemoProvider:
    def search(self, query, max_results=3):
        return [_DOC]


def demo_components():
    return _DemoLLM(), _DemoProvider()
