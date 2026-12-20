import type { ReportState } from "./app";
import { chipFor } from "./app";
import { type Provenance, type RecordResult, recordPasses, type Report } from "./lib/verify";
import { Chip, Hash, Section } from "./ui";

export function VerifyView({ state, onRun }: { state: ReportState; onRun: () => void }) {
  return (
    <article class="leading-relaxed">
      <h1 id="screen-title" class="text-2xl font-semibold">
        Verify the ledger
      </h1>
      <p class="mt-4">
        Your browser downloads the public bundle and checks it with WebCrypto SHA-256: the size
        and hash of every file in the manifest, the bundle hash over the canonical manifest, and
        for each ledger record its hash, both as published and rebuilt from canonical JSON, and its
        link to the record before it. Nothing is sent anywhere.
      </p>
      <p class="mt-2">
        A pass shows that the published ledger is internally consistent and unchanged since it was
        published. It does not prove that the computations were run honestly.
      </p>

      <div class="mt-4 flex items-center gap-3">
        <button
          type="button"
          class="border border-line bg-panel px-3 py-1.5 text-sm disabled:opacity-60"
          disabled={state.status === "running"}
          onClick={onRun}
        >
          Run again
        </button>
        <Chip state={chipFor(state)} />
        <p role="status" class="text-sm">
          {statusText(state)}
        </p>
      </div>

      {state.status === "done" && <Results report={state.report} />}
    </article>
  );
}

function statusText(state: ReportState): string {
  if (state.status === "not-run") return "Not run yet.";
  if (state.status === "running") return "Verifying the bundle.";
  return state.report.outcome === "pass" ? "Every check passes." : "Verification failed.";
}

function Results({ report }: { report: Report }) {
  return (
    <>
      {report.fatal !== null && (
        <p role="alert" class="mt-4 border border-fail bg-panel p-3">
          Verification stopped: {report.fatal}
        </p>
      )}

      {report.checks.length > 0 && (
        <Section title="Checks">
          <div class="overflow-x-auto">
            <table class="w-full border-collapse text-sm">
              <caption class="sr-only">Bundle checks and their results</caption>
              <thead>
                <tr class="border-b border-line text-left text-muted">
                  <th scope="col" class="py-1.5 pr-4 font-normal">Check</th>
                  <th scope="col" class="py-1.5 pr-4 font-normal">Result</th>
                  <th scope="col" class="py-1.5 font-normal">Detail</th>
                </tr>
              </thead>
              <tbody>
                {report.checks.map((c) => (
                  <tr key={c.label} class="border-b border-line align-top">
                    <th scope="row" class="py-1.5 pr-4 text-left font-normal">{c.label}</th>
                    <td class="py-1.5 pr-4"><Chip state={c.outcome} /></td>
                    <td class="py-1.5 font-mono text-xs leading-5 [overflow-wrap:anywhere]">{c.detail}</td>
                  </tr>
                ))}
              </tbody>
            </table>
          </div>
        </Section>
      )}

      {report.records.length > 0 && (
        <Section title="Ledger records">
          <div class="overflow-x-auto">
            <table class="w-full border-collapse text-sm">
              <caption class="sr-only">
                Each ledger record in chain order with the result of its three hash checks
              </caption>
              <thead>
                <tr class="border-b border-line text-left text-muted">
                  <th scope="col" class="py-1.5 pr-3 font-normal">Pos</th>
                  <th scope="col" class="py-1.5 pr-3 font-normal">Type</th>
                  <th scope="col" class="py-1.5 pr-3 font-normal">Record</th>
                  <th scope="col" class="py-1.5 pr-3 font-normal">Hash</th>
                  <th scope="col" class="py-1.5 pr-3 font-normal">File bytes</th>
                  <th scope="col" class="py-1.5 pr-3 font-normal">Canonical rebuild</th>
                  <th scope="col" class="py-1.5 font-normal">Chain link</th>
                </tr>
              </thead>
              <tbody>
                {report.records.map((r) => (
                  <tr key={r.pos + r.recordId} class="border-b border-line">
                    <td class="py-1.5 pr-3 font-mono">{r.pos}</td>
                    <td class="py-1.5 pr-3">{r.recordType}</td>
                    <th scope="row" class="py-1.5 pr-3 text-left font-mono font-normal">{r.recordId}</th>
                    <td class="py-1.5 pr-3"><Hash value={r.recordHash} short /></td>
                    <td class="py-1.5 pr-3"><Chip state={r.fileHash} /></td>
                    <td class="py-1.5 pr-3"><Chip state={r.recomputed} /></td>
                    <td class="py-1.5"><Chip state={r.chainLink} /></td>
                  </tr>
                ))}
              </tbody>
            </table>
          </div>
          <div class="mt-4 space-y-2">
            {report.records.map((r) => (
              <RecordDetails key={r.pos + r.recordId} record={r} />
            ))}
          </div>
        </Section>
      )}
    </>
  );
}

function RecordDetails({ record }: { record: RecordResult }) {
  return (
    <details class="border border-line bg-panel">
      <summary class="cursor-pointer px-3 py-2 text-sm">
        Record {record.pos}, <span class="font-mono">{record.recordId}</span>:{" "}
        {recordPasses(record) ? "passes" : "fails"}
      </summary>
      <dl class="grid gap-x-4 gap-y-1 px-3 pb-3 text-sm md:grid-cols-[10rem_1fr]">
        <Row label="Record hash"><Hash value={record.recordHash} /></Row>
        <Row label="File"><a class="font-mono break-all" href={`bundle/${record.file}`}>{record.file}</a></Row>
        {record.problems.length > 0 && (
          <Row label="Problems">
            <ul class="list-disc pl-5">
              {record.problems.map((p) => <li key={p}>{p}</li>)}
            </ul>
          </Row>
        )}
        {record.provenance !== null && <ProvenanceRows provenance={record.provenance} />}
      </dl>
    </details>
  );
}

function ProvenanceRows({ provenance }: { provenance: Provenance }) {
  return (
    <>
      <Row label="Provider"><span class="font-mono">{provenance.provider}</span></Row>
      <Row label="Dataset"><span class="font-mono">{provenance.symbol} {provenance.dataset} {provenance.period}</span></Row>
      <Row label="Rows"><span class="font-mono">{provenance.rowCount}</span></Row>
      <Row label="Accessed"><span class="font-mono">{provenance.accessedAt}</span></Row>
      <Row label="Terms">{provenance.terms}</Row>
      <Row label="License">{provenance.license}</Row>
      <Row label="Sources">
        <ul>
          {provenance.sources.map((s) => (
            <li key={s.name} class="mb-1">
              <span class="font-mono break-all">{s.url !== "" ? s.url : s.name}</span>
              <br />
              <span class="text-muted">SHA-256 </span>
              <Hash value={s.sha256} />
            </li>
          ))}
        </ul>
      </Row>
    </>
  );
}

function Row({ label, children }: { label: string; children: preact.ComponentChildren }) {
  return (
    <>
      <dt class="text-muted">{label}</dt>
      <dd class="min-w-0">{children}</dd>
    </>
  );
}
