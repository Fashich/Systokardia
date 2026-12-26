/**
 * In-browser verification of the public bundle (docs/PUBLIC_BUNDLE.md).
 *
 * Mirrors `systokardia verify-static`: every file listed in the manifest has its size and
 * SHA-256, the bundle hash covers the manifest, and each ledger record hashes to its
 * `record_hash`, both as published bytes and when its canonical JSON is rebuilt here, with each
 * `prev_hash` linking to the record before it. Every value comes from the bundle; nothing is
 * filled in when a file is missing.
 */

import {
  canonicalize,
  field,
  JsonError,
  JsonNumber,
  type JsonObject,
  type JsonValue,
  parseJson,
  textOf,
} from "./canonical";

export type Fetcher = (path: string) => Promise<Uint8Array>;

export type Outcome = "pass" | "fail";

export interface Check {
  label: string;
  outcome: Outcome;
  detail: string;
}

export interface Source {
  name: string;
  url: string;
  sha256: string;
}

export interface Provenance {
  provider: string;
  symbol: string;
  dataset: string;
  period: string;
  rowCount: string;
  accessedAt: string;
  terms: string;
  license: string;
  sources: Source[];
}

export interface RecordResult {
  pos: string;
  recordType: string;
  recordId: string;
  file: string;
  recordHash: string;
  fileHash: Outcome;
  recomputed: Outcome;
  chainLink: Outcome;
  problems: string[];
  provenance: Provenance | null;
}

export interface BundleFacts {
  schemaVersion: string;
  bundleHash: string;
  ledgerTip: string;
  asOf: string;
  fileCount: number;
}

export interface Report {
  facts: BundleFacts | null;
  checks: Check[];
  records: RecordResult[];
  outcome: Outcome;
  /** Set when verification could not continue, for example a missing manifest. */
  fatal: string | null;
}

const HEX64 = /^[0-9a-f]{64}$/;
const SUPPORTED_SCHEMA = "1";

/** SHA-256 of bytes as lowercase hex, with WebCrypto. */
export async function sha256Hex(bytes: Uint8Array): Promise<string> {
  const digest = await crypto.subtle.digest("SHA-256", bytes as Uint8Array<ArrayBuffer>);
  return [...new Uint8Array(digest)].map((b) => b.toString(16).padStart(2, "0")).join("");
}

const decoder = new TextDecoder("utf-8", { fatal: true });
const encoder = new TextEncoder();

/** A fetcher that reads files over HTTP below `base` (for example "bundle/"). */
export function httpFetcher(base: string): Fetcher {
  return async (path) => {
    const response = await fetch(base + path, { cache: "no-store" });
    if (!response.ok) throw new Error(`${path}: HTTP ${response.status}`);
    return new Uint8Array(await response.arrayBuffer());
  };
}

class Stop extends Error {}

function str(value: JsonValue | undefined, what: string): string {
  const text = textOf(value);
  if (typeof value !== "string" || text === undefined) throw new Stop(`${what} is missing`);
  return text;
}

function hash(value: JsonValue | undefined, what: string): string {
  const text = str(value, what);
  if (!HEX64.test(text)) throw new Stop(`${what} is not a SHA-256 hex digest`);
  return text;
}

function provenanceOf(body: JsonValue): Provenance | null {
  if (textOf(field(body, "record_type")) !== "dataset") return null;
  const provenance = field(field(body, "manifest"), "provenance");
  const terms = field(provenance, "terms");
  const rawSources = field(provenance, "sources");
  const sources: Source[] = Array.isArray(rawSources)
    ? rawSources.map((s) => ({
        name: textOf(field(s, "name")) ?? "",
        url: textOf(field(s, "url")) ?? "",
        sha256: textOf(field(s, "sha256")) ?? "",
      }))
    : [];
  const termsTitle = textOf(field(terms, "title")) ?? "";
  const termsVersion = textOf(field(terms, "version"));
  return {
    provider: textOf(field(body, "provider")) ?? "",
    symbol: textOf(field(body, "symbol")) ?? "",
    dataset: textOf(field(body, "dataset")) ?? "",
    period: textOf(field(body, "period")) ?? "",
    rowCount: textOf(field(body, "row_count")) ?? "",
    accessedAt: textOf(field(provenance, "accessed_at")) ?? "",
    terms: termsVersion === undefined ? termsTitle : `${termsTitle}, version ${termsVersion}`,
    license: textOf(field(terms, "license")) ?? "",
    sources,
  };
}

/**
 * The type a record's own fields state. Run records carry no `record_type`: their hashed body
 * starts from the first ledger version, which held runs only, so they are known by `run_id`.
 */
function statedType(body: JsonValue): string | undefined {
  const stated = field(body, "record_type");
  if (stated !== undefined) return textOf(stated);
  return textOf(field(body, "run_id")) === undefined ? undefined : "run";
}

export interface Summary {
  facts: BundleFacts;
  recordCount: number;
}

/**
 * Read the bundle facts shown in the run strip, before any verification. Throws with a short
 * reason when the manifest or chain cannot be read; callers show that instead of any value.
 */
export async function readSummary(get: Fetcher): Promise<Summary> {
  try {
    const manifest = parseJson(decoder.decode(await get("manifest.json")));
    const files = field(manifest, "files");
    const schema = field(manifest, "schema_version");
    if (!(schema instanceof JsonNumber)) throw new Stop("schema_version is missing");
    if (!Array.isArray(files)) throw new Stop("manifest files list is missing");
    const chain = parseJson(decoder.decode(await get("ledger/chain.json")));
    const records = field(chain, "records");
    if (!Array.isArray(records)) throw new Stop("chain records list is missing");
    return {
      facts: {
        schemaVersion: schema.text,
        bundleHash: hash(field(manifest, "bundle_hash"), "bundle_hash"),
        ledgerTip: hash(field(manifest, "ledger_tip"), "ledger_tip"),
        asOf: str(field(manifest, "as_of"), "as_of"),
        fileCount: files.length,
      },
      recordCount: records.length,
    };
  } catch (error) {
    throw new Error(message(error), { cause: error });
  }
}

/** Verify the bundle served by `get`. Never throws; failures are part of the report. */
export async function verifyBundle(get: Fetcher): Promise<Report> {
  const report: Report = { facts: null, checks: [], records: [], outcome: "fail", fatal: null };
  const cache = new Map<string, Promise<Uint8Array>>();
  const read = (path: string): Promise<Uint8Array> => {
    let pending = cache.get(path);
    if (pending === undefined) {
      pending = get(path);
      cache.set(path, pending);
    }
    return pending;
  };
  const check = (label: string, ok: boolean, detail: string): boolean => {
    report.checks.push({ label, outcome: ok ? "pass" : "fail", detail });
    return ok;
  };

  try {
    let manifest: JsonValue;
    try {
      manifest = parseJson(decoder.decode(await read("manifest.json")));
    } catch (error) {
      throw new Stop(`manifest.json could not be read: ${message(error)}`);
    }
    if (!(manifest instanceof Map)) throw new Stop("manifest.json is not a JSON object");

    const schema = textOf(field(manifest, "schema_version"));
    if (!(field(manifest, "schema_version") instanceof JsonNumber) || schema !== SUPPORTED_SCHEMA) {
      throw new Stop(`unsupported schema_version ${schema ?? "(missing)"}`);
    }
    const bundleHash = hash(field(manifest, "bundle_hash"), "bundle_hash");
    const ledgerTip = hash(field(manifest, "ledger_tip"), "ledger_tip");
    const asOf = str(field(manifest, "as_of"), "as_of");
    const files = field(manifest, "files");
    if (!Array.isArray(files)) throw new Stop("manifest files list is missing");
    report.facts = {
      schemaVersion: schema,
      bundleHash,
      ledgerTip,
      asOf,
      fileCount: files.length,
    };

    // Bundle hash: canonical JSON of the manifest without bundle_hash.
    const unsigned: JsonObject = new Map(manifest);
    unsigned.delete("bundle_hash");
    const recomputedBundle = await sha256Hex(encoder.encode(canonicalize(unsigned)));
    check(
      "Bundle hash",
      recomputedBundle === bundleHash,
      recomputedBundle === bundleHash
        ? "recomputed from the canonical manifest and matches"
        : `recomputed ${recomputedBundle}, manifest says ${bundleHash}`,
    );

    // Every listed file: size and SHA-256.
    const listed = new Map<string, string>();
    let badFiles = 0;
    for (const entry of files) {
      const path = str(field(entry, "path"), "file path");
      const expected = hash(field(entry, "sha256"), `sha256 of ${path}`);
      const size = textOf(field(entry, "bytes"));
      listed.set(path, expected);
      try {
        const bytes = await read(path);
        const actual = await sha256Hex(bytes);
        if (actual !== expected || String(bytes.length) !== size) badFiles++;
      } catch {
        badFiles++;
      }
    }
    check(
      "File hashes",
      badFiles === 0,
      badFiles === 0
        ? `${listed.size} of ${listed.size} files match their size and SHA-256`
        : `${badFiles} of ${listed.size} files are missing or differ from the manifest`,
    );

    // The hash chain.
    if (!listed.has("ledger/chain.json")) throw new Stop("ledger/chain.json is not in the manifest");
    let chain: JsonValue;
    try {
      chain = parseJson(decoder.decode(await read("ledger/chain.json")));
    } catch (error) {
      throw new Stop(`ledger/chain.json could not be read: ${message(error)}`);
    }
    const genesis = hash(field(chain, "genesis_hash"), "genesis_hash");
    const tipHash = hash(field(chain, "tip_hash"), "tip_hash");
    const entries = field(chain, "records");
    if (!Array.isArray(entries)) throw new Stop("chain records list is missing");

    let previous = genesis;
    let expectedPos = 1;
    for (const entry of entries) {
      const result = await verifyRecord(entry, previous, expectedPos, listed, read);
      report.records.push(result);
      previous = result.recordHash;
      expectedPos++;
    }
    const passing = report.records.filter((r) => recordPasses(r)).length;
    check(
      "Ledger records",
      passing === report.records.length,
      `${passing} of ${report.records.length} records pass`,
    );
    const tipOk = previous === tipHash && tipHash === ledgerTip;
    check(
      "Chain tip",
      tipOk,
      tipOk
        ? "the last record hash equals the chain tip and the manifest's ledger_tip"
        : `last record ${previous}, chain tip ${tipHash}, manifest ${ledgerTip}`,
    );

    report.outcome = report.checks.every((c) => c.outcome === "pass") ? "pass" : "fail";
  } catch (error) {
    report.fatal = message(error);
    report.outcome = "fail";
  }
  return report;
}

async function verifyRecord(
  entry: JsonValue,
  previous: string,
  expectedPos: number,
  listed: Map<string, string>,
  read: Fetcher,
): Promise<RecordResult> {
  const pos = textOf(field(entry, "pos")) ?? "";
  const recordType = textOf(field(entry, "record_type")) ?? "";
  const recordId = textOf(field(entry, "record_id")) ?? "";
  const file = textOf(field(entry, "file")) ?? "";
  const recordHash = textOf(field(entry, "record_hash")) ?? "";
  const result: RecordResult = {
    pos,
    recordType,
    recordId,
    file,
    recordHash,
    fileHash: "fail",
    recomputed: "fail",
    chainLink: "fail",
    problems: [],
    provenance: null,
  };
  if (pos !== String(expectedPos)) result.problems.push(`position ${pos}, expected ${expectedPos}`);
  if (!HEX64.test(recordHash)) result.problems.push("record_hash is not a SHA-256 hex digest");
  if (!listed.has(file)) result.problems.push("record file is not listed in the manifest");

  let bytes: Uint8Array;
  try {
    bytes = await read(file);
  } catch (error) {
    result.problems.push(`record file could not be read: ${message(error)}`);
    return result;
  }
  const fileHash = await sha256Hex(bytes);
  result.fileHash = fileHash === recordHash ? "pass" : "fail";
  if (result.fileHash === "fail") result.problems.push("file bytes do not hash to record_hash");

  let body: JsonValue;
  try {
    body = parseJson(decoder.decode(bytes));
  } catch (error) {
    result.problems.push(`record is not valid JSON: ${message(error)}`);
    return result;
  }
  const rebuilt = await sha256Hex(encoder.encode(canonicalize(body)));
  result.recomputed = rebuilt === recordHash ? "pass" : "fail";
  if (result.recomputed === "fail") {
    result.problems.push("canonical JSON rebuilt from the record does not hash to record_hash");
  }

  const prev = textOf(field(body, "prev_hash"));
  result.chainLink = prev === previous ? "pass" : "fail";
  if (result.chainLink === "fail") result.problems.push("prev_hash does not link to the record before");
  if (statedType(body) !== recordType) {
    result.problems.push("record_type differs from the chain entry");
  }
  result.provenance = provenanceOf(body);
  return result;
}

/** A record passes when it has no problem at all, hashes and chain link included. */
export function recordPasses(record: RecordResult): boolean {
  return record.problems.length === 0;
}

function message(error: unknown): string {
  if (error instanceof Stop || error instanceof JsonError) return error.message;
  if (error instanceof Error) return error.message;
  return String(error);
}
