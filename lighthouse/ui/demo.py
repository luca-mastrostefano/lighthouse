"""A scripted, offline run for the UI demo -- no API key or tokens needed.

Replays a small EV deck through the real engine (orchestrator, gate, research steps), so
the dashboard shows genuine events: research docs, a built argument graph, gate results,
and a clean completion. Same shape as the test fakes, kept here so the lib has no test deps.
"""

from __future__ import annotations

import json

from lighthouse.research import Document

_DOC = Document(source_id="bnef", kind="live_data", url="https://about.bnef.com",
                title="EV Outlook",
                content="Global passenger EV sales were 17,300,000 units in 2024, projected "
                        "to reach 39,000,000 by 2030 (~14% CAGR).")

_PLANNER = {"nodes": [
    {"id": "thesis", "kind": "thesis", "text": "Take selective exposure to the EV sector.", "slide": 1},
    {"id": "sec_market", "kind": "section", "text": "Market Size & Growth", "slide": 2},
    {"id": "pt_growth", "kind": "point", "text": "EV demand is structurally growing.", "slide": 2},
    {"id": "sec_risks", "kind": "section", "text": "Risks", "slide": 3},
    {"id": "pt_risk", "kind": "point", "text": "Battery supply-chain concentration.", "slide": 3},
    {"id": "rec", "kind": "recommendation", "text": "Take risk-managed EV exposure.", "slide": 4},
], "edges": [
    {"src": "pt_growth", "dst": "sec_market", "relation": "supports"},
    {"src": "sec_market", "dst": "thesis", "relation": "supports"},
    {"src": "pt_risk", "dst": "sec_risks", "relation": "supports"},
    {"src": "sec_risks", "dst": "thesis", "relation": "supports"},
    {"src": "pt_growth", "dst": "rec", "relation": "supports"},
]}

_CLAIMS = {"claims": [
    {"id": "ev_2024", "metric": "ev_units", "entity": "global", "period": "2024",
     "value": 17_300_000, "unit": "units",
     "source_ref": {"source_id": "bnef", "span": "17,300,000 units in 2024", "kind": "live_data"},
     "attach_to": "pt_growth"},
    {"id": "ev_2030", "metric": "ev_units", "entity": "global", "period": "2030",
     "value": 39_000_000, "unit": "units",
     "source_ref": {"source_id": "bnef", "span": "reach 39,000,000 by 2030", "kind": "live_data"},
     "attach_to": "pt_growth"},
]}

_BLUEPRINT = {"deck_type": "investment memo", "sections": [
    {"title": "Market Size & Growth", "purpose": "size the EV opportunity and its trajectory"},
    {"title": "Risks", "purpose": "supply-chain and demand risks"},
]}

_NARRATION = {"titles": [
    {"slide": 1, "title": "Take selective EV exposure"},
    {"slide": 2, "title": "EV demand is accelerating"},
    {"slide": 3, "title": "Supply-chain risks concentrate in China"},
    {"slide": 4, "title": "Take risk-managed EV exposure"},
]}

_SCRIPT = [
    {"queries": ["global EV market size and growth"]},  # seed (complete_json)
    _BLUEPRINT,                                          # blueprint (complete_tool)
    _PLANNER,                                            # planner (complete_tool)
    _NARRATION,                                          # narration (complete_tool)
    {"queries": ["EV unit sales 2024 and 2030 forecast"]},  # needs (complete_json)
    _CLAIMS,                                             # claims (complete_tool)
]


class _DemoLLM:
    def __init__(self):
        self._q = list(_SCRIPT)

    has_credentials = True

    def complete_json(self, system, user, max_tokens=2048, retries=2, tools=None):
        return self._q.pop(0)

    def complete_tool(self, system, user, schema, tool_name="emit", max_tokens=4096):
        if "bullets" in schema.get("properties", {}):  # per-slide writer (not part of the script)
            return {"headline": "",  # keep the planner's slide title in the demo
                    "bullets": ["Adoption is broadening across regions and vehicle segments.",
                                "Falling battery costs keep widening the addressable market.",
                                "Growth concentrates among scaled, cost-advantaged makers."],
                    "figure_claim_ids": []}
        return self._q.pop(0)


class _DemoProvider:
    def search(self, query, max_results=3):
        return [_DOC]


def demo_components():
    return _DemoLLM(), _DemoProvider()
