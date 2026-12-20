/**
 * Canonical JSON (ADR 0002) for the browser verifier.
 *
 * The parser keeps every number as the text it was written with, because JavaScript cannot tell
 * `1` from `1.0` and writes `1e-05` differently from Python. The serializer sorts object keys by
 * Unicode code point and escapes strings the way Python's `json.dumps(ensure_ascii=True)` does.
 * The shared vectors in `tests/vectors/canonical_json.json` are the contract.
 */

/** A JSON number, kept as the exact text from the source. */
export class JsonNumber {
  constructor(readonly text: string) {}
}

export type JsonValue = null | boolean | string | JsonNumber | JsonValue[] | JsonObject;

/** A JSON object; a Map so that keys such as `__proto__` stay plain data. */
export type JsonObject = Map<string, JsonValue>;

export class JsonError extends Error {
  override name = "JsonError";
}

const NUMBER = /-?(?:0|[1-9]\d*)(?:\.\d+)?(?:[eE][+-]?\d+)?/y;
const WHITESPACE = new Set([" ", "\t", "\n", "\r"]);
const SIMPLE_ESCAPES: Record<string, string> = {
  '"': '"',
  "\\": "\\",
  "/": "/",
  b: "\b",
  f: "\f",
  n: "\n",
  r: "\r",
  t: "\t",
};

/** Parse strict JSON text. Refuses NaN, infinity, duplicate keys and trailing content. */
export function parseJson(text: string): JsonValue {
  let i = 0;

  const fail = (what: string): never => {
    throw new JsonError(`${what} at offset ${i}`);
  };

  const skipWhitespace = (): void => {
    while (i < text.length && WHITESPACE.has(text[i] ?? "")) i++;
  };

  const expectLiteral = (word: string): void => {
    if (text.startsWith(word, i)) {
      i += word.length;
    } else {
      fail("unexpected character");
    }
  };

  const parseString = (): string => {
    i++; // opening quote
    let out = "";
    for (;;) {
      if (i >= text.length) fail("unterminated string");
      const ch = text[i] ?? "";
      if (ch === '"') {
        i++;
        return out;
      }
      if (ch === "\\") {
        const esc = text[i + 1] ?? "";
        if (esc === "u") {
          const hex = text.slice(i + 2, i + 6);
          if (!/^[0-9a-fA-F]{4}$/.test(hex)) fail("bad unicode escape");
          out += String.fromCharCode(Number.parseInt(hex, 16));
          i += 6;
        } else {
          const simple = SIMPLE_ESCAPES[esc];
          if (simple === undefined) return fail("bad escape");
          out += simple;
          i += 2;
        }
        continue;
      }
      if (ch.charCodeAt(0) < 0x20) fail("control character in string");
      out += ch;
      i++;
    }
  };

  const parseValue = (): JsonValue => {
    skipWhitespace();
    const ch = text[i];
    if (ch === "{") {
      i++;
      const obj: JsonObject = new Map();
      skipWhitespace();
      if (text[i] === "}") {
        i++;
        return obj;
      }
      for (;;) {
        skipWhitespace();
        if (text[i] !== '"') fail("expected a key");
        const key = parseString();
        if (obj.has(key)) fail(`duplicate key ${JSON.stringify(key)}`);
        skipWhitespace();
        if (text[i] !== ":") fail("expected ':'");
        i++;
        obj.set(key, parseValue());
        skipWhitespace();
        if (text[i] === ",") {
          i++;
        } else if (text[i] === "}") {
          i++;
          return obj;
        } else {
          fail("expected ',' or '}'");
        }
      }
    }
    if (ch === "[") {
      i++;
      const arr: JsonValue[] = [];
      skipWhitespace();
      if (text[i] === "]") {
        i++;
        return arr;
      }
      for (;;) {
        arr.push(parseValue());
        skipWhitespace();
        if (text[i] === ",") {
          i++;
        } else if (text[i] === "]") {
          i++;
          return arr;
        } else {
          fail("expected ',' or ']'");
        }
      }
    }
    if (ch === '"') return parseString();
    if (ch === "t") {
      expectLiteral("true");
      return true;
    }
    if (ch === "f") {
      expectLiteral("false");
      return false;
    }
    if (ch === "n") {
      expectLiteral("null");
      return null;
    }
    NUMBER.lastIndex = i;
    const match = NUMBER.exec(text);
    if (match === null) return fail("unexpected character");
    i += match[0].length;
    return new JsonNumber(match[0]);
  };

  const value = parseValue();
  skipWhitespace();
  if (i !== text.length) fail("trailing content");
  return value;
}

/** Compare two strings by Unicode code point (Python's order), not by UTF-16 code unit. */
export function compareCodePoints(a: string, b: string): number {
  let i = 0;
  let j = 0;
  while (i < a.length && j < b.length) {
    const ca = a.codePointAt(i) ?? 0;
    const cb = b.codePointAt(j) ?? 0;
    if (ca !== cb) return ca < cb ? -1 : 1;
    i += ca > 0xffff ? 2 : 1;
    j += cb > 0xffff ? 2 : 1;
  }
  const restA = a.length - i;
  const restB = b.length - j;
  return restA === restB ? 0 : restA < restB ? -1 : 1;
}

const SHORT_ESCAPES: Record<number, string> = {
  0x22: '\\"',
  0x5c: "\\\\",
  0x0a: "\\n",
  0x0d: "\\r",
  0x09: "\\t",
  0x08: "\\b",
  0x0c: "\\f",
};

/** Quote a string as Python's json.dumps(ensure_ascii=True) does. */
export function quote(value: string): string {
  let out = '"';
  for (let k = 0; k < value.length; k++) {
    const unit = value.charCodeAt(k);
    const short = SHORT_ESCAPES[unit];
    if (short !== undefined) {
      out += short;
    } else if (unit < 0x20 || unit > 0x7e) {
      out += "\\u" + unit.toString(16).padStart(4, "0");
    } else {
      out += value.charAt(k);
    }
  }
  return out + '"';
}

/** Write a parsed value as canonical JSON text. */
export function canonicalize(value: JsonValue): string {
  if (value === null) return "null";
  if (value === true) return "true";
  if (value === false) return "false";
  if (typeof value === "string") return quote(value);
  if (value instanceof JsonNumber) return value.text;
  if (Array.isArray(value)) return "[" + value.map(canonicalize).join(",") + "]";
  const keys = [...value.keys()].sort(compareCodePoints);
  return (
    "{" +
    keys.map((key) => quote(key) + ":" + canonicalize(value.get(key) ?? null)).join(",") +
    "}"
  );
}

/** Read a field of a parsed object; undefined if the value is not an object or lacks the key. */
export function field(value: JsonValue | undefined, key: string): JsonValue | undefined {
  return value instanceof Map ? value.get(key) : undefined;
}

/** The text of a string or number field, for display and comparison; undefined otherwise. */
export function textOf(value: JsonValue | undefined): string | undefined {
  if (typeof value === "string") return value;
  if (value instanceof JsonNumber) return value.text;
  return undefined;
}
