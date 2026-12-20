import { readFileSync } from "node:fs";
import { fileURLToPath } from "node:url";

import { describe, expect, it } from "vitest";

// Contrast of the handoff tokens as used for text, in both themes (WCAG 2.2 AA: 4.5 to 1).
const css = readFileSync(fileURLToPath(new URL("../src/styles.css", import.meta.url)), "utf-8");

function block(selector: string): Record<string, string> {
  const start = css.indexOf(selector + " {");
  const body = css.slice(css.indexOf("{", start) + 1, css.indexOf("}", start));
  return Object.fromEntries(
    [...body.matchAll(/--([a-z]+):\s*(#[0-9a-f]{6});/g)].map((m) => [m[1] ?? "", m[2] ?? ""]),
  );
}

const dark = block(":root");
const light = { ...dark, ...block(':root[data-theme="light"]') };

function luminance(hex: string): number {
  const channels = [1, 3, 5].map((i) => Number.parseInt(hex.slice(i, i + 2), 16) / 255);
  const [r = 0, g = 0, b = 0] = channels.map((c) =>
    c <= 0.04045 ? c / 12.92 : ((c + 0.055) / 1.055) ** 2.4,
  );
  return 0.2126 * r + 0.7152 * g + 0.0722 * b;
}

function ratio(a: string, b: string): number {
  const [hi, lo] = [luminance(a), luminance(b)].sort((x, y) => y - x);
  return ((hi ?? 0) + 0.05) / ((lo ?? 0) + 0.05);
}

describe.each([
  ["dark", dark],
  ["light", light],
])("%s theme", (_name, theme) => {
  it("defines every token", () => {
    for (const key of ["bg", "panel", "border", "text", "muted", "accent", "warn", "fail"]) {
      expect(theme[key]).toMatch(/^#[0-9a-f]{6}$/);
    }
  });

  it.each([
    ["text", "bg"],
    ["text", "panel"],
    ["muted", "bg"],
    ["muted", "panel"],
  ])("%s on %s is at least 4.5 to 1", (fg, bg) => {
    expect(ratio(theme[fg] ?? "", theme[bg] ?? "")).toBeGreaterThanOrEqual(4.5);
  });
});

it("light theme overrides the surface tokens only", () => {
  expect(Object.keys(block(':root[data-theme="light"]')).sort()).toEqual(
    ["bg", "border", "muted", "panel", "text"].sort(),
  );
});
