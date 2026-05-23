"""Structural / narrative-coherence checks over the argument graph.

These target the stated complaint -- *narrative & coherence* -- which numeric checks
cannot see. They catch mechanical incoherence: a deck that promises a thesis it never
supports, a recommendation with no evidence behind it, slides connected to nothing, or
a required section simply missing (an omission a claim-by-claim check is blind to).

Edges with relation "supports" point src -> dst (src is evidence for dst).
"""

from __future__ import annotations

from collections import defaultdict

from lighthouse.ir import DeckIR
from lighthouse.verify.base import Violation

DEFAULT_REQUIRED_SECTIONS = ["Risks"]


def _supports_incoming(ir: DeckIR) -> dict[str, list[str]]:
    incoming: dict[str, list[str]] = defaultdict(list)
    for e in ir.edges:
        if e.relation == "supports":
            incoming[e.dst].append(e.src)
    return incoming


class RequiredStructure:
    """Omission check: the deck must contain the sections a finance audience expects."""

    name = "required_structure"
    severity = "hard"

    def __init__(self, required_sections: list[str] | None = None):
        self.required_sections = (
            required_sections if required_sections is not None else DEFAULT_REQUIRED_SECTIONS
        )

    def targets(self, ir: DeckIR) -> list[str]:
        return ["deck"]  # a deck-wide check

    def check(self, ir: DeckIR) -> list[Violation]:
        out: list[Violation] = []
        kinds = {n.kind for n in ir.nodes}
        for required_kind in ("thesis", "recommendation"):
            if required_kind not in kinds:
                out.append(
                    Violation(
                        self.name, self.severity, "deck",
                        f"deck has no {required_kind} node",
                        f"retype the node that states the {required_kind} to kind "
                        f"'{required_kind}', or add a new '{required_kind}' node (and, for a "
                        f"recommendation, a supporting edge from a key point)",
                    )
                )
        section_text = " ".join(
            n.text.lower() for n in ir.nodes if n.kind == "section"
        )
        for section in self.required_sections:
            if section.lower() not in section_text:
                out.append(
                    Violation(
                        self.name, self.severity, "deck",
                        f"required section '{section}' is missing",
                        f"add a '{section}' section with supporting points",
                    )
                )
        return out


class PromisePayoff:
    """Every thesis and recommendation must be backed by supporting evidence."""

    name = "promise_payoff"
    severity = "hard"

    def targets(self, ir: DeckIR) -> list[str]:
        return [n.id for n in ir.nodes if n.kind in ("thesis", "recommendation")]

    def check(self, ir: DeckIR) -> list[Violation]:
        incoming = _supports_incoming(ir)
        out: list[Violation] = []
        for n in ir.nodes:
            if n.kind in ("thesis", "recommendation") and not incoming.get(n.id):
                out.append(
                    Violation(
                        self.name, self.severity, n.id,
                        f"{n.kind} '{n.text}' has no supporting evidence",
                        "add a supporting point/section, or cut the claim",
                    )
                )
        return out


class OrphanSlides:
    """Nodes wired to nothing add length without advancing the argument."""

    name = "orphan_slides"
    severity = "warn"

    def targets(self, ir: DeckIR) -> list[str]:
        return [n.id for n in ir.nodes if n.kind != "thesis"]

    def check(self, ir: DeckIR) -> list[Violation]:
        connected: set[str] = set()
        for e in ir.edges:
            connected.add(e.src)
            connected.add(e.dst)
        out: list[Violation] = []
        for n in ir.nodes:
            if n.kind == "thesis":
                continue  # the root may legitimately have only incoming edges
            if n.id not in connected:
                out.append(
                    Violation(
                        self.name, self.severity, n.id,
                        f"slide '{n.text}' is not connected to the argument",
                        "link it to the thesis/recommendation or remove it",
                    )
                )
        return out
