// PptxGenJS render backend (skill-faithful create-from-scratch path).
// Reads a SlideSpec payload {title, slides:[{slide,title,bullets,figures:[{label,display}]}]}
// produced deterministically from the verified IR, and emits a polished .pptx.
//
//   node render.mjs <input.json> <output.pptx>
//
// The content is fixed by the payload -- this file only decides how it LOOKS, never what
// numbers appear, so "every figure ties to the ledger" is preserved.

import { readFileSync } from "node:fs";
import PptxGenJS from "pptxgenjs";
import { T, shadow } from "./theme.mjs";

const [inPath, outPath] = process.argv.slice(2);
const data = JSON.parse(readFileSync(inPath, "utf8"));

const pres = new PptxGenJS();
pres.defineLayout({ name: "W", width: 13.333, height: 7.5 }); // 16:9
pres.layout = "W";

pres.defineSlideMaster({
  title: "TITLE",
  background: { color: T.ink },
  objects: [{ rect: { x: 0.9, y: 2.7, w: 0.18, h: 1.7, fill: { color: T.accent } } }],
});
pres.defineSlideMaster({
  title: "CONTENT",
  background: { color: T.bg },
  objects: [{ rect: { x: 0, y: 0, w: 13.333, h: 0.16, fill: { color: T.accent } } }],
  slideNumber: { x: 12.7, y: 7.05, w: 0.5, color: T.muted, fontFace: T.font, fontSize: 9 },
});

// ---- title slide ----------------------------------------------------------------------
const cover = pres.addSlide({ masterName: "TITLE" });
cover.addText(data.title, {
  x: 1.2, y: 2.6, w: 10.9, h: 1.5, fontSize: 40, bold: true, color: "FFFFFF", fontFace: T.font,
});
cover.addText("Investment memorandum", {
  x: 1.2, y: 4.15, w: 10.9, h: 0.5, fontSize: 16, color: T.accentSoft, fontFace: T.font,
});

// ---- content slides -------------------------------------------------------------------
const PAGE_W = 13.333, M = 0.6, BODY_Y = 1.75, BODY_H = 5.1;

for (const s of data.slides) {
  const slide = pres.addSlide({ masterName: "CONTENT" });
  slide.addText(s.title, {
    x: M, y: 0.4, w: PAGE_W - 2 * M, h: 1.0, fontSize: 26, bold: true,
    color: T.ink, fontFace: T.font, valign: "top", fit: "shrink",  // never overflow the slide
  });
  slide.addShape(pres.ShapeType.line, {
    x: M, y: 1.5, w: PAGE_W - 2 * M, h: 0, line: { color: T.rule, width: 1 },
  });

  const hasRight = s.chart || s.cards.length > 0;
  const hasBullets = s.bullets.length > 0;
  const bulletW = hasRight ? 7.0 : PAGE_W - 2 * M;

  if (hasBullets) {
    slide.addText(
      s.bullets.map((b) => ({
        text: b,
        options: { bullet: { code: "2022", indent: 14 }, breakLine: true, paraSpaceAfter: 12 },
      })),
      { x: M, y: BODY_Y, w: bulletW, h: BODY_H, fontSize: 15, color: T.ink, fontFace: T.font,
        valign: "top", fit: "shrink" },  // shrink rather than overflow if bullets run long
    );
  }

  const colX = M + bulletW + 0.5, colW = PAGE_W - M - (M + bulletW + 0.5);
  let y = BODY_Y;

  if (s.chart) {
    const chartH = 3.0;
    slide.addChart(pres.ChartType.bar, [{ name: "series", labels: s.chart.labels, values: s.chart.values }], {
      x: colX, y, w: colW, h: chartH,
      barDir: "col", chartColors: [T.accent], showLegend: false, showTitle: false,
      showValue: true, dataLabelColor: T.ink, dataLabelFontFace: T.font, dataLabelFontSize: 9,
      dataLabelFormatCode: s.chart.formatCode, dataLabelPosition: "outEnd",
      catAxisLabelColor: T.muted, catAxisLabelFontFace: T.font, catAxisLabelFontSize: 9,
      valAxisHidden: true, valGridLine: { color: T.rule, size: 1, style: "solid" },
      catGridLine: { style: "none" }, chartArea: { fill: { color: T.bg } },
    });
    y += chartH + 0.1;
    if (s.chart.caption) {
      slide.addText(s.chart.caption, {
        x: colX, y, w: colW, h: 0.3, fontSize: 10, italic: true, color: T.muted,
        fontFace: T.font, align: "center", margin: 0,
      });
      y += 0.4;
    }
  }

  // leftover (non-charted) figures as metric cards; fewer slots when a chart is above them
  const cards = s.cards.slice(0, s.chart ? 2 : 5);
  if (cards.length) {
    const gap = 0.22, avail = BODY_Y + BODY_H - y;
    const cardH = Math.min(1.25, (avail - gap * (cards.length - 1)) / cards.length);
    for (const c of cards) {
      slide.addShape(pres.ShapeType.roundRect, {
        x: colX, y, w: colW, h: cardH, rectRadius: 0.07,
        fill: { color: T.card }, line: { color: T.rule, width: 1 }, shadow: shadow(),
      });
      slide.addText(c.display, {
        x: colX + 0.22, y: y + 0.12, w: colW - 0.44, h: cardH * 0.55,
        fontSize: 23, bold: true, color: T.accent, fontFace: T.font, margin: 0, valign: "bottom",
        fit: "shrink",  // never let a long value spill out of the card
      });
      slide.addText(c.label, {
        x: colX + 0.22, y: y + cardH * 0.6, w: colW - 0.44, h: cardH * 0.35,
        fontSize: 11, color: T.muted, fontFace: T.font, margin: 0, valign: "top",
      });
      y += cardH + gap;
    }
  }

  if (s.sources && s.sources.length) {  // provenance footnote, bottom-left (slide number is bottom-right)
    slide.addText(`Source: ${s.sources.join(", ")}`, {
      x: M, y: 7.05, w: PAGE_W - 2 * M - 0.6, h: 0.3, fontSize: 9, italic: true,
      color: T.muted, fontFace: T.font, valign: "bottom", margin: 0,
    });
  }
}

await pres.writeFile({ fileName: outPath });
