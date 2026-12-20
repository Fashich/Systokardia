import { readFileSync } from "node:fs";
import { fileURLToPath } from "node:url";

import { describe, expect, it } from "vitest";

import {
  canonicalize,
  compareCodePoints,
  JsonError,
  JsonNumber,
  parseJson,
  quote,
} from "../src/lib/canonical";
import { sha256Hex } from "../src/lib/verify";

interface Case {
  name: string;
  input: string;
  canonical: string;
  sha256: string;
}

interface Vectors {
  version: number;
  cases: Case[];
  rejects: { name: string; input: string }[];
}

const vectorsPath = fileURLToPath(
  new URL("../../tests/vectors/canonical_json.json", import.meta.url),
);
const vectors = JSON.parse(readFileSync(vectorsPath, "utf-8")) as Vectors;

describe("shared canonical JSON vectors (tests/vectors/canonical_json.json)", () => {
  it("is version 1 with cases and rejects", () => {
    expect(vectors.version).toBe(1);
    expect(vectors.cases.length).toBeGreaterThan(10);
    expect(vectors.rejects.length).toBeGreaterThan(0);
  });

  it.each(vectors.cases.map((c) => [c.name, c] as const))("%s", async (_name, c) => {
    const canonical = canonicalize(parseJson(c.input));
    expect(canonical).toBe(c.canonical);
    expect(await sha256Hex(new TextEncoder().encode(canonical))).toBe(c.sha256);
    // Canonical text is a fixed point.
    expect(canonicalize(parseJson(c.canonical))).toBe(c.canonical);
  });

  it.each(vectors.rejects.map((r) => [r.name, r.input] as const))("refuses %s", (_name, input) => {
    expect(() => parseJson(input)).toThrow(JsonError);
  });
});

describe("parser", () => {
  it("keeps number text exactly", () => {
    const value = parseJson("[1.0, 1e-05, -0.0, 12345678901234567890]");
    expect(value).toEqual([
      new JsonNumber("1.0"),
      new JsonNumber("1e-05"),
      new JsonNumber("-0.0"),
      new JsonNumber("12345678901234567890"),
    ]);
  });

  it.each([
    ["duplicate keys", '{"a":1,"a":2}'],
    ["trailing comma", "[1,]"],
    ["trailing content", "{} x"],
    ["leading zero", "01"],
    ["bare dot", "1."],
    ["plus sign", "+1"],
    ["raw control character", '"a\nb"'],
    ["bad escape", '"\\x"'],
    ["short unicode escape", '"\\u12"'],
    ["unterminated string", '"abc'],
    ["single quotes", "'a'"],
    ["empty input", ""],
    ["missing colon", '{"a" 1}'],
    ["missing value", '{"a":}'],
    ["unclosed array", "[1"],
    ["unclosed object", '{"a":1'],
    ["bad literal", "nul"],
    ["non-string key", "{1:2}"],
  ])("refuses %s", (_name, input) => {
    expect(() => parseJson(input)).toThrow(JsonError);
  });

  it("treats __proto__ as a plain key", () => {
    const value = parseJson('{"__proto__":{"x":1}}');
    expect(canonicalize(value)).toBe('{"__proto__":{"x":1}}');
  });

  it("keeps lone surrogates and escapes them", () => {
    expect(canonicalize(parseJson('"\\ud800"'))).toBe('"\\ud800"');
  });

  it("accepts all JSON whitespace", () => {
    expect(canonicalize(parseJson(' \t\r\n{ "a" : [ 1 , true ] }\n'))).toBe('{"a":[1,true]}');
  });
});

describe("helpers", () => {
  it("orders by code point, not UTF-16 unit", () => {
    expect(compareCodePoints("\uffff", "\u{1f600}")).toBe(-1);
    expect(compareCodePoints("\u{1f600}", "\uffff")).toBe(1);
    expect(compareCodePoints("a", "ab")).toBe(-1);
    expect(compareCodePoints("ab", "a")).toBe(1);
    expect(compareCodePoints("x", "x")).toBe(0);
  });

  it("quotes like Python with ensure_ascii", () => {
    expect(quote("/\u007f\u0001\"\\")).toBe('"/\\u007f\\u0001\\"\\\\"');
  });
});
