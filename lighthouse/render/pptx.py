"""Render slide specs to a .pptx file.

Deliberately thin: this is the boundary layer. Visual polish (templates, branding,
real charts) lives here and nowhere else, so the analytical core stays independent of
the output format.
"""

from __future__ import annotations

from pptx import Presentation

from lighthouse.ir import DeckIR
from lighthouse.render.slides import SlideSpec, build_slides


def _format_value(value: float, unit: str) -> str:
    if unit in ("ratio", "%"):
        return f"{value * 100:.1f}%"
    return f"{value:,.0f} {unit}"


def render_pptx(ir: DeckIR, path: str) -> str:
    specs: list[SlideSpec] = build_slides(ir)
    prs = Presentation()
    title_and_content = prs.slide_layouts[1]

    for spec in specs:
        slide = prs.slides.add_slide(title_and_content)
        slide.shapes.title.text = spec.title
        body = slide.placeholders[1].text_frame
        body.clear()

        lines = list(spec.bullets) + [
            f"{f.label}: {_format_value(f.value, f.unit)}" for f in spec.figures
        ]
        for i, line in enumerate(lines or [""]):
            para = body.paragraphs[0] if i == 0 else body.add_paragraph()
            para.text = line

    prs.save(path)
    return path
