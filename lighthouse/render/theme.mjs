// Finance deck theme. IMPORTANT: hex colors carry NO leading '#' -- PptxGenJS corrupts
// the file if you include it (per the skill's pptxgenjs guidance).
export const T = {
  bg: "FFFFFF",
  ink: "0F172A",        // near-black slate, body + headings
  muted: "64748B",      // slate-500, labels / secondary
  accent: "1D4ED8",     // blue-700, primary accent
  accentSoft: "BFDBFE", // blue-200, on dark backgrounds
  card: "F8FAFC",       // slate-50, metric card fill
  rule: "E2E8F0",       // slate-200, hairlines
  chartColors: ["1D4ED8", "0EA5E9", "14B8A6", "F59E0B", "EF4444", "8B5CF6"],
  font: "Arial",        // present in both PowerPoint and LibreOffice (visual-QA)
};

// PptxGenJS mutates option objects in place, so every shadow must be a fresh object.
export const shadow = () => ({ type: "outer", blur: 5, offset: 2, angle: 90, color: "000000", opacity: 0.12 });
