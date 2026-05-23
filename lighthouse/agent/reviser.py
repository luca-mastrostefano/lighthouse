"""LLM-backed reviser: turn located violations into a targeted IR patch.

The model never edits the deck directly. It returns a small JSON *patch* describing the
minimal change, which `apply_patch` applies to the IR deterministically. That keeps the
edit auditable and localized (only the offending nodes/claims move), and it makes the
real work -- patch application -- testable without the model via a fake client.
"""

from __future__ import annotations

import json
from dataclasses import asdict

from lighthouse.ir import ArgumentNode, DeckIR, Edge
from lighthouse.llm import LLMClient
from lighthouse.verify import Violation

VALID_KINDS = {"thesis", "section", "point", "evidence", "recommendation"}

REPAIR_SYSTEM = """You repair a financial deck's structured representation.
Given violations (each with a location and suggested fix), the relevant claims, and the
full node/edge outline, return ONLY a JSON patch using any of these keys:
  "set_values":  {claim_id: number}              correct a claim's value
  "set_text":    {node_id: string}               rewrite a node's text
  "set_kind":    {node_id: kind}                  retype a mislabeled node (e.g. a section
                                                  that actually holds the recommendation)
  "drop_claims": [claim_id]                       remove a claim entirely
  "add_edges":   [{"src","dst","relation"}]       add a supports/depends_on edge
  "add_nodes":   [{"id","kind","text","slide"}]   add a missing section/point/slide
  "drop_edges":  [{"src","dst"}]                  remove an edge
  "drop_nodes":  [node_id]                        remove a redundant/orphan/empty node
relation is supports|depends_on; kind is thesis|section|point|evidence|recommendation.
To fix an unsupported thesis/recommendation, add a supporting edge (and a point node if
needed); to fix a missing recommendation, retype the node that holds the recommendation
prose. Change only what the violations require.
Any text you write (set_text / add_nodes) is rendered onto a slide: keep it SHORT and complete
-- a title is at most ~12 words, a point/evidence node one short sentence (~15 words). Never
write a paragraph or pile clauses into one node."""

PATCH_SCHEMA = {
    "type": "object",
    "properties": {
        "set_values": {"type": "object"},
        "set_text": {"type": "object"},
        "set_kind": {"type": "object"},
        "drop_claims": {"type": "array", "items": {"type": "string"}},
        "drop_nodes": {"type": "array", "items": {"type": "string"}},
        "add_edges": {"type": "array", "items": {"type": "object"}},
        "add_nodes": {"type": "array", "items": {"type": "object"}},
        "drop_edges": {"type": "array", "items": {"type": "object"}},
    },
}


# models (esp. lighter ones) sometimes return a patch field with the wrong type
# (a string instead of an object/array); coerce so a bad shape can't crash the run.
def _as_dict(v) -> dict:
    return v if isinstance(v, dict) else {}


def _as_list(v) -> list:
    return v if isinstance(v, list) else []


def apply_patch(ir: DeckIR, patch: dict) -> DeckIR:
    """Apply a patch defensively: a malformed entry (bad value, missing field, wrong type)
    is skipped rather than crashing the run -- repair is best-effort, and the gate re-checks."""
    ir = ir.model_copy(deep=True)
    for cid, value in _as_dict(patch.get("set_values")).items():
        try:
            ir.claim(cid).value = float(value)
        except (KeyError, ValueError, TypeError):
            pass  # ignore unknown ids / non-numeric values
    for nid, text in _as_dict(patch.get("set_text")).items():
        try:
            node = ir.node(nid)
            if not node.locked:  # a locked title is final -- never rewrite it
                node.text = text
        except KeyError:
            pass
    for nid, kind in _as_dict(patch.get("set_kind")).items():
        if kind in VALID_KINDS:  # guard: an invalid kind would break rendering/checks
            try:
                ir.node(nid).kind = kind
            except KeyError:
                pass
    for node in _as_list(patch.get("add_nodes")):
        try:
            ir.nodes.append(ArgumentNode(**node))
        except Exception:
            pass  # skip a malformed node spec rather than abort the fix
    for edge in _as_list(patch.get("add_edges")):
        try:
            ir.edges.append(Edge(**edge))
        except Exception:
            pass
    drop = {c for c in _as_list(patch.get("drop_claims")) if isinstance(c, str)}
    if drop:
        ir.claims = [c for c in ir.claims if c.id not in drop]
        for n in ir.nodes:  # keep references from dangling
            n.claim_ids = [cid for cid in n.claim_ids if cid not in drop]
    drop_edges = {(d.get("src"), d.get("dst")) for d in _as_list(patch.get("drop_edges")) if isinstance(d, dict)}
    if drop_edges:
        ir.edges = [e for e in ir.edges if (e.src, e.dst) not in drop_edges]
    drop_nodes = {n for n in _as_list(patch.get("drop_nodes")) if isinstance(n, str)}
    if drop_nodes:
        ir.nodes = [n for n in ir.nodes if n.id not in drop_nodes]
        ir.edges = [e for e in ir.edges if e.src not in drop_nodes and e.dst not in drop_nodes]
    return ir


def _relevant(ir: DeckIR, violations: list[Violation]) -> dict:
    locations = " ".join(v.location for v in violations)
    return {
        "violations": [asdict(v) for v in violations],
        "claims": [c.model_dump() for c in ir.claims if c.id in locations],
        # full (lightweight) outline so structural fixes know what to connect to
        "nodes": [n.model_dump() for n in ir.nodes],
        "edges": [e.model_dump() for e in ir.edges],
    }


def summarize_patch(patch: dict) -> list[dict]:
    """Flatten a patch into {op, target, detail} entries -- the actual change applied, shown
    next to the finding it resolved."""
    ops: list[dict] = []
    for tid, val in _as_dict(patch.get("set_values")).items():
        ops.append({"op": "set_values", "target": tid, "detail": str(val)})
    for tid, txt in _as_dict(patch.get("set_text")).items():
        ops.append({"op": "set_text", "target": tid, "detail": str(txt)})
    for tid, kind in _as_dict(patch.get("set_kind")).items():
        ops.append({"op": "set_kind", "target": tid, "detail": str(kind)})
    for tid in _as_list(patch.get("drop_claims")):
        ops.append({"op": "drop_claim", "target": tid})
    for tid in _as_list(patch.get("drop_nodes")):
        ops.append({"op": "drop_node", "target": tid})
    for e in _as_list(patch.get("add_edges")):
        if isinstance(e, dict):
            ops.append({"op": "add_edge", "target": f"{e.get('src')}→{e.get('dst')}"})
    for e in _as_list(patch.get("drop_edges")):
        if isinstance(e, dict):
            ops.append({"op": "drop_edge", "target": f"{e.get('src')}→{e.get('dst')}"})
    for n in _as_list(patch.get("add_nodes")):
        if isinstance(n, dict):
            ops.append({"op": "add_node", "target": n.get("id"), "detail": str(n.get("text", ""))})
    return ops


class LLMReviser:
    def __init__(self, llm: LLMClient | None = None, observer=None):
        self.llm = llm or LLMClient()
        self.observer = observer

    def __call__(self, ir: DeckIR, violations: list[Violation]) -> DeckIR:
        # a repair can add several nodes/edges with text -- give the tool room so it isn't truncated
        patch = self.llm.complete_tool(REPAIR_SYSTEM, json.dumps(_relevant(ir, violations)),
                                       PATCH_SCHEMA, max_tokens=8192)
        if self.observer is not None:  # stream the actual repair so the UI can show "how"
            self.observer({"type": "patch", "ops": summarize_patch(patch)})
        return apply_patch(ir, patch)
