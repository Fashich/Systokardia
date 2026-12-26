import { readFile } from "node:fs/promises";
import { fileURLToPath } from "node:url";

import { describe, expect, it } from "vitest";

import { canonicalize, parseJson } from "../src/lib/canonical";
import { type Fetcher, recordPasses, sha256Hex, verifyBundle } from "../src/lib/verify";

// The committed public bundle (real ledger records, exported by `systokardia export-static`).
const BUNDLE = fileURLToPath(new URL("../../site/bundle/", import.meta.url));

const fromDisk: Fetcher = async (path) => new Uint8Array(await readFile(BUNDLE + path));

// A test bundle with one record of every type (tests/bundle_fixture.py). The committed bundle
// holds only the types the real ledger has so far.
const EVERY_TYPE = JSON.parse(
  await readFile(
    fileURLToPath(new URL("../../tests/vectors/bundle_every_type.json", import.meta.url)),
    "utf-8",
  ),
) as Record<string, string>;

const encode = (text: string): Uint8Array => new TextEncoder().encode(text);
const decode = (bytes: Uint8Array): string => new TextDecoder().decode(bytes);

/** A fetcher that serves the committed bundle with some files replaced or removed. */
function tampered(changes: Record<string, string | null>): Fetcher {
  return async (path) => {
    if (path in changes) {
      const text = changes[path];
      if (text === null || text === undefined) throw new Error(`${path}: HTTP 404`);
      return encode(text);
    }
    return fromDisk(path);
  };
}

async function text(path: string): Promise<string> {
  return decode(await fromDisk(path));
}

/** Rewrite a JSON file of the bundle and return its new text. */
async function rewrite(path: string, change: (value: unknown) => void): Promise<string> {
  const value = JSON.parse(await text(path)) as unknown;
  change(value);
  return JSON.stringify(value);
}

describe("committed bundle", () => {
  it("passes every check", async () => {
    const report = await verifyBundle(fromDisk);
    expect(report.fatal).toBeNull();
    expect(report.outcome).toBe("pass");
    expect(report.checks.map((c) => [c.label, c.outcome])).toEqual([
      ["Bundle hash", "pass"],
      ["File hashes", "pass"],
      ["Ledger records", "pass"],
      ["Chain tip", "pass"],
    ]);
    expect(report.records.length).toBeGreaterThan(0);
    expect(report.records.every(recordPasses)).toBe(true);
  });

  it("reports facts read from the manifest", async () => {
    const manifest = JSON.parse(await text("manifest.json")) as Record<string, unknown>;
    const report = await verifyBundle(fromDisk);
    expect(report.facts).toEqual({
      schemaVersion: String(manifest.schema_version),
      bundleHash: manifest.bundle_hash,
      ledgerTip: manifest.ledger_tip,
      asOf: manifest.as_of,
      fileCount: (manifest.files as unknown[]).length,
    });
  });

  it("rebuilds each record's canonical text byte for byte", async () => {
    const chain = JSON.parse(await text("ledger/chain.json")) as { records: { file: string }[] };
    for (const entry of chain.records) {
      const record = await text(entry.file);
      expect(canonicalize(parseJson(record))).toBe(record);
    }
  });

  it("shows dataset provenance from the record", async () => {
    const report = await verifyBundle(fromDisk);
    const first = report.records[0];
    const body = JSON.parse(await text(first?.file ?? "")) as Record<string, unknown>;
    expect(first?.provenance?.provider).toBe(body.provider);
    expect(first?.provenance?.rowCount).toBe(String(body.row_count));
    expect(first?.provenance?.sources.length).toBeGreaterThan(0);
  });
});

describe("bundle with every record type", () => {
  /** Serve the test bundle, optionally with a changed chain.json. */
  const serve =
    (chain?: string): Fetcher =>
    (path) => {
      const body = path === "ledger/chain.json" && chain !== undefined ? chain : EVERY_TYPE[path];
      return body === undefined
        ? Promise.reject(new Error(`${path}: HTTP 404`))
        : Promise.resolve(encode(body));
    };

  /** The chain with the entry of one type relabelled as another. */
  const relabel = (from: string, to: string): string => {
    const chain = JSON.parse(EVERY_TYPE["ledger/chain.json"] ?? "") as {
      records: { record_type: string }[];
    };
    for (const entry of chain.records) if (entry.record_type === from) entry.record_type = to;
    return JSON.stringify(chain);
  };

  it("passes, runs included", async () => {
    const report = await verifyBundle(serve());
    expect(report.records.map((r) => [r.recordType, r.problems])).toEqual([
      ["dataset", []],
      ["run", []],
      ["family", []],
      ["registration", []],
    ]);
    expect(report.outcome).toBe("pass");
  });

  it.each([
    ["run", "dataset"],
    ["dataset", "run"],
    ["family", "run"],
    ["registration", "run"],
  ])("fails a %s labelled as a %s", async (from, to) => {
    const report = await verifyBundle(serve(relabel(from, to)));
    const wrong = report.records.filter((r) => r.problems.length > 0);
    expect(wrong.map((r) => r.problems)).toEqual([["record_type differs from the chain entry"]]);
    expect(report.outcome).toBe("fail");
  });
});

describe("tampered bundle", () => {
  it("fails without a manifest and shows no facts", async () => {
    const report = await verifyBundle(tampered({ "manifest.json": null }));
    expect(report.outcome).toBe("fail");
    expect(report.facts).toBeNull();
    expect(report.fatal).toMatch(/manifest\.json could not be read/);
  });

  it("fails when the manifest is not JSON", async () => {
    const report = await verifyBundle(tampered({ "manifest.json": "{oops" }));
    expect(report.fatal).toMatch(/manifest\.json could not be read/);
  });

  it("fails on an unknown schema version", async () => {
    const manifest = await rewrite("manifest.json", (m) => {
      (m as Record<string, unknown>).schema_version = 2;
    });
    const report = await verifyBundle(tampered({ "manifest.json": manifest }));
    expect(report.fatal).toMatch(/unsupported schema_version 2/);
  });

  it("fails when the manifest changes after hashing", async () => {
    const manifest = await rewrite("manifest.json", (m) => {
      (m as Record<string, unknown>).as_of = "2000-01-01T00:00:00Z";
    });
    const report = await verifyBundle(tampered({ "manifest.json": manifest }));
    expect(report.outcome).toBe("fail");
    expect(report.checks.find((c) => c.label === "Bundle hash")?.outcome).toBe("fail");
  });

  it("fails when a listed file changes or is missing", async () => {
    const changed = await verifyBundle(tampered({ "NOTICE.md": "changed" }));
    expect(changed.checks.find((c) => c.label === "File hashes")?.detail).toMatch(/^1 of /);
    const missing = await verifyBundle(tampered({ "ATTRIBUTION.md": null }));
    expect(missing.outcome).toBe("fail");
  });

  it("fails a record whose bytes change, even with equal meaning", async () => {
    const chain = JSON.parse(await text("ledger/chain.json")) as { records: { file: string }[] };
    const file = chain.records[0]?.file ?? "";
    const pretty = JSON.stringify(JSON.parse(await text(file)), null, 2);
    const report = await verifyBundle(tampered({ [file]: pretty }));
    const first = report.records[0];
    expect(first?.fileHash).toBe("fail");
    // The canonical text rebuilt from the pretty copy still hashes to record_hash.
    expect(first?.recomputed).toBe("pass");
    expect(report.outcome).toBe("fail");
  });

  it("fails a record whose content changes", async () => {
    const chain = JSON.parse(await text("ledger/chain.json")) as { records: { file: string }[] };
    const file = chain.records[0]?.file ?? "";
    const record = await rewrite(file, (r) => {
      (r as Record<string, unknown>).row_count = 1;
    });
    const report = await verifyBundle(tampered({ [file]: record }));
    expect(report.records[0]?.recomputed).toBe("fail");
    expect(report.outcome).toBe("fail");
  });

  it("fails a record that is not JSON or cannot be read", async () => {
    const chain = JSON.parse(await text("ledger/chain.json")) as { records: { file: string }[] };
    const file = chain.records[0]?.file ?? "";
    const broken = await verifyBundle(tampered({ [file]: "{" }));
    expect(broken.records[0]?.problems.join(" ")).toMatch(/not valid JSON/);
    const gone = await verifyBundle(tampered({ [file]: null }));
    expect(gone.records[0]?.problems.join(" ")).toMatch(/could not be read/);
  });

  it("fails a broken chain link and a wrong tip", async () => {
    const chain = await rewrite("ledger/chain.json", (c) => {
      const value = c as { genesis_hash: string; tip_hash: string; records: unknown[] };
      value.genesis_hash = "f".repeat(64);
      value.tip_hash = "e".repeat(64);
    });
    const report = await verifyBundle(tampered({ "ledger/chain.json": chain }));
    expect(report.records[0]?.chainLink).toBe("fail");
    expect(report.checks.find((c) => c.label === "Chain tip")?.outcome).toBe("fail");
  });

  it("fails reordered or mislabelled chain entries", async () => {
    const chain = await rewrite("ledger/chain.json", (c) => {
      const value = c as { records: { pos: number; record_type: string; file: string }[] };
      const first = value.records[0];
      if (first !== undefined) {
        first.pos = 7;
        first.record_type = "run";
      }
    });
    const report = await verifyBundle(tampered({ "ledger/chain.json": chain }));
    const problems = report.records[0]?.problems.join(" ") ?? "";
    expect(problems).toMatch(/position 7, expected 1/);
    expect(problems).toMatch(/record_type differs/);
    expect(report.outcome).toBe("fail");
  });

  it("fails a chain entry that points outside the manifest", async () => {
    const chain = await rewrite("ledger/chain.json", (c) => {
      const value = c as { records: { file: string }[] };
      const first = value.records[0];
      if (first !== undefined) first.file = "ledger/records/unlisted.json";
    });
    const report = await verifyBundle(
      tampered({ "ledger/chain.json": chain, "ledger/records/unlisted.json": "{}" }),
    );
    expect(report.records[0]?.problems.join(" ")).toMatch(/not listed in the manifest/);
  });

  it("stops when chain.json is missing from the manifest or unreadable", async () => {
    const manifest = await rewrite("manifest.json", (m) => {
      const value = m as { files: { path: string }[] };
      value.files = value.files.filter((f) => f.path !== "ledger/chain.json");
    });
    const unlisted = await verifyBundle(tampered({ "manifest.json": manifest }));
    expect(unlisted.fatal).toMatch(/chain\.json is not in the manifest/);
    const unreadable = await verifyBundle(tampered({ "ledger/chain.json": "[" }));
    expect(unreadable.fatal).toMatch(/chain\.json could not be read/);
  });

  it("stops on malformed manifest fields", async () => {
    const badHash = await rewrite("manifest.json", (m) => {
      (m as Record<string, unknown>).ledger_tip = "xyz";
    });
    expect((await verifyBundle(tampered({ "manifest.json": badHash }))).fatal).toMatch(
      /ledger_tip is not a SHA-256/,
    );
    const noFiles = await rewrite("manifest.json", (m) => {
      delete (m as Record<string, unknown>).files;
    });
    expect((await verifyBundle(tampered({ "manifest.json": noFiles }))).fatal).toMatch(
      /files list is missing/,
    );
    const notObject = await verifyBundle(tampered({ "manifest.json": "[]" }));
    expect(notObject.fatal).toMatch(/not a JSON object/);
  });

  it("hashes like sha256sum", async () => {
    expect(await sha256Hex(encode("abc"))).toBe(
      "ba7816bf8f01cfea414140de5dae2223b00361a396177a9cb410ff61f20015ad",
    );
  });
});

describe("summary for the run strip", () => {
  it("reads facts and the record count from the bundle", async () => {
    const { readSummary } = await import("../src/lib/verify");
    const chain = JSON.parse(await text("ledger/chain.json")) as { records: unknown[] };
    const manifest = JSON.parse(await text("manifest.json")) as Record<string, unknown>;
    const summary = await readSummary(fromDisk);
    expect(summary.recordCount).toBe(chain.records.length);
    expect(summary.facts.bundleHash).toBe(manifest.bundle_hash);
  });

  it.each([
    ["missing manifest", { "manifest.json": null }, /HTTP 404/],
    ["no schema", { "manifest.json": "{}" }, /schema_version is missing/],
    ["no files", { "manifest.json": '{"schema_version":1}' }, /files list is missing/],
    ["no chain records", { "ledger/chain.json": "{}" }, /records list is missing/],
  ] as const)("throws on %s", async (_name, changes, pattern) => {
    const { readSummary } = await import("../src/lib/verify");
    await expect(readSummary(tampered({ ...changes }))).rejects.toThrow(pattern);
  });
});
