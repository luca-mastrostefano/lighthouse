"""The intermediate representation (IR) for a financial deck.

This is the single source of truth. Prose and charts are *rendered from* this
structure, never the other way around. Two slides that cite the same ledger cell
cannot disagree by construction.

The IR has three linked layers:
  - Claims ledger:  typed quantitative facts, each with provenance.
  - Argument graph: nodes (thesis / sections / points / recommendation) and edges
                    (supports / depends_on), mapped onto slides.
  - Source index:   handled in `lighthouse.ingest`; claims point into it via SourceRef.
"""

from __future__ import annotations

from typing import Literal

from pydantic import BaseModel, Field


class SourceRef(BaseModel):
    """Provenance for a single value: which source, and the exact supporting span."""

    source_id: str
    span: str  # the exact text/locator in the source that contains the value
    kind: Literal["user_doc", "live_data", "assumption"]


class Claim(BaseModel):
    """A typed quantitative fact.

    Either grounded (``source_ref`` set) or derived from other claims
    (``derived_from`` non-empty, e.g. a growth rate computed from two revenues).
    A claim with neither is unsourced and the grounding constraint will flag it.
    """

    id: str
    metric: str  # e.g. "revenue", "ebitda", "gross_margin", "yoy_growth"
    entity: str  # e.g. "AcmeCo", "Segment A"
    period: str  # e.g. "FY2024", "Q1 2026"
    value: float
    unit: str  # e.g. "EUR", "%", "x", "ratio"
    source_ref: SourceRef | None = None
    derived_from: list[str] = Field(default_factory=list)  # claim ids


class ArgumentNode(BaseModel):
    """A node in the deck's argument graph, optionally mapped to a slide."""

    id: str
    kind: Literal["thesis", "section", "point", "evidence", "recommendation"]
    text: str
    slide: int | None = None
    claim_ids: list[str] = Field(default_factory=list)  # claims asserted here
    locked: bool = False  # a finalized slide title -- the reviser must not rewrite it


class Edge(BaseModel):
    src: str
    dst: str
    relation: Literal["supports", "depends_on"]


class DeckIR(BaseModel):
    title: str
    claims: list[Claim] = Field(default_factory=list)
    nodes: list[ArgumentNode] = Field(default_factory=list)
    edges: list[Edge] = Field(default_factory=list)

    def claim(self, claim_id: str) -> Claim:
        """Look up a claim by id (raises KeyError if absent)."""
        for c in self.claims:
            if c.id == claim_id:
                return c
        raise KeyError(claim_id)

    def node(self, node_id: str) -> ArgumentNode:
        for n in self.nodes:
            if n.id == node_id:
                return n
        raise KeyError(node_id)
