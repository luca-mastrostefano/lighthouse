"""Render slide specs to a .pptx file via the PptxGenJS backend.

The boundary layer: it serializes the (verified, ledger-sourced) `SlideSpec`s to JSON and
hands them to `render.mjs`, which decides only how the deck LOOKS. Figures are formatted
here and passed as fixed strings, so the renderer can never restate a number -- "every
figure ties to the ledger" survives the Python->Node hop.
"""

from __future__ import annotations

import json
import subprocess
from collections import OrderedDict
from pathlib import Path

from lighthouse.ir import DeckIR
from lighthouse.render.slides import Figure, SlideSpec, build_slides

_RENDERER = Path(__file__).parent / "render.mjs"


def _format_value(value: float, unit: str) -> str:
    if unit in ("ratio", "%"):
        return f"{value * 100:.1f}%"
    a = abs(value)  # abbreviate big numbers so a card value (e.g. 20.7M) doesn't overflow
    if a >= 1e9:
        num = f"{value / 1e9:.1f}B"
    elif a >= 1e6:
        num = f"{value / 1e6:.1f}M"
    elif a >= 1e4:
        num = f"{value / 1e3:.1f}K"
    else:
        num = f"{value:,.0f}"
    return f"{num} {unit}"


def _build_chart(unit: str, figs: list[Figure]) -> dict:
    """A same-unit group rendered as a bar chart. Values are scaled to a common magnitude
    (so labels read 120.0 / 128.0, not 120000000) with the scale named in the caption."""
    values, labels = [f.value for f in figs], [f.label for f in figs]
    if unit in ("ratio", "%"):
        return {"caption": "", "labels": labels, "values": [v * 100 for v in values],
                "formatCode": '0.0"%"'}
    peak = max((abs(v) for v in values), default=1) or 1
    div, suffix = next((d, s) for d, s in ((1e9, "B"), (1e6, "M"), (1e3, "K"), (1, "")) if peak >= d)
    return {"caption": f"{unit} ({suffix})" if suffix else unit, "labels": labels,
            "values": [v / div for v in values], "formatCode": "#,##0.0"}


def _chart_and_cards(figs: list[Figure]) -> tuple[dict | None, list[dict]]:
    """Charts need >=2 comparable (same-unit) bars to be meaningful; the first such group
    becomes the slide's bar chart, every other figure stays a metric card."""
    groups: OrderedDict[str, list[Figure]] = OrderedDict()
    for f in figs:
        groups.setdefault(f.unit, []).append(f)
    chart, charted_unit = None, None
    for unit, members in groups.items():
        if len(members) >= 2:
            chart, charted_unit = _build_chart(unit, members), unit
            break
    cards = [{"label": f.label, "display": _format_value(f.value, f.unit)}
             for f in figs if f.unit != charted_unit]
    return chart, cards


def _payload(ir: DeckIR) -> dict:
    specs: list[SlideSpec] = build_slides(ir)
    slides = []
    for s in specs:
        chart, cards = _chart_and_cards(s.figures)
        sources = []  # provenance footnote: the sources behind this slide's figures
        for f in s.figures:
            ref = ir.claim(f.claim_id).source_ref
            if ref and ref.source_id:
                sources.append(ref.source_id)
        slides.append({"slide": s.slide, "title": s.title, "bullets": s.bullets,
                       "chart": chart, "cards": cards,
                       "sources": list(dict.fromkeys(sources))[:3]})
    return {"title": ir.title, "slides": slides}


def render_pptx(ir: DeckIR, path: str) -> str:
    spec_path = Path(path).with_suffix(".json")
    spec_path.write_text(json.dumps(_payload(ir)))
    try:
        proc = subprocess.run(
            ["node", str(_RENDERER), str(spec_path), path],
            capture_output=True, text=True,
        )
    except FileNotFoundError as e:  # node not on PATH
        raise RuntimeError(
            "Node.js is required to render decks (PptxGenJS backend). Install Node 18+ "
            "and run `npm install` in the project root."
        ) from e
    if proc.returncode != 0:
        raise RuntimeError(f"pptx render failed:\n{proc.stderr or proc.stdout}")
    spec_path.unlink(missing_ok=True)  # leave it on failure for debugging
    return path
