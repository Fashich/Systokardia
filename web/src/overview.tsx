import { useEffect, useState } from "preact/hooks";

import type { SummaryState } from "./app";
import type { Fetcher } from "./lib/verify";
import { NoticeText, Section } from "./ui";

const REPO = "https://github.com/Fashich/Systokardia";

type Notices = { status: "loading" } | { status: "ok"; notice: string; attribution: string } | { status: "error"; message: string };

export function Overview({ fetcher, summary }: { fetcher: Fetcher; summary: SummaryState }) {
  const [notices, setNotices] = useState<Notices>({ status: "loading" });

  useEffect(() => {
    const decode = (bytes: Uint8Array): string => new TextDecoder("utf-8", { fatal: true }).decode(bytes);
    Promise.all([fetcher("NOTICE.md"), fetcher("ATTRIBUTION.md")]).then(
      ([notice, attribution]) => {
        setNotices({ status: "ok", notice: decode(notice), attribution: decode(attribution) });
      },
      (error: unknown) => {
        setNotices({ status: "error", message: error instanceof Error ? error.message : String(error) });
      },
    );
  }, [fetcher]);

  return (
    <article class="leading-relaxed">
      <h1 id="screen-title" class="text-2xl font-semibold">
        Systokardia
      </h1>
      <p class="mt-1 text-muted">Auditable risk research lab.</p>
      <p class="mt-4">
        Systokardia studies financial time series with methods from cardiac signal analysis,
        validates every experiment against backtest overfitting, and records each run in an
        append-only ledger whose records are linked by SHA-256 hashes, so results can be audited
        and re-run.
      </p>

      <Section title="Status">
        <p>
          Built so far: the run ledger and its hash chain, and the data layer, which downloads
          public market data, checks it against the provider's checksums, normalizes it and records
          its provenance. There are no research results yet. No analysis run has been published,
          so this site shows no metrics, charts or scores.
        </p>
        <LedgerLine summary={summary} />
      </Section>

      <Section title="What this site shows">
        <ul class="list-disc pl-5">
          <li>The published ledger records, byte for byte as they were hashed.</li>
          <li>
            The provenance of each dataset: provider, source files and their checksums, row count
            and the terms it was used under.
          </li>
          <li>
            A check you run in your browser that recomputes every hash. <a href="#/verify">Verify the ledger</a>.
          </li>
        </ul>
      </Section>

      <Section title="What it does not show">
        <ul class="list-disc pl-5">
          <li>
            No raw data, trades or bar series. Binance Vision data contributes provenance only, as
            its terms allow.
          </li>
          <li>No research results, forecasts, signals or scores.</li>
          <li>No synthetic or simulated data.</li>
          <li>
            No computation on this site other than the hash check in your browser: no accounts,
            no tracking, no requests to third parties.
          </li>
        </ul>
      </Section>

      <Section title="What a passing check means">
        <p>
          A pass shows that the published ledger is internally consistent and unchanged since it
          was published. It does not prove that the computations were run honestly.
        </p>
      </Section>

      <Section title="Read further">
        <ul class="list-disc pl-5">
          <li>
            <a href={REPO}>Source code and documentation</a>
          </li>
          <li>
            <a href={`${REPO}/tree/main/docs/adr`}>Architecture decision records</a>
          </li>
          <li>
            <a href={`${REPO}/blob/main/docs/PUBLIC_BUNDLE.md`}>Public bundle format</a>
          </li>
          <li>
            <a href={`${REPO}/blob/main/docs/METHODOLOGY.md`}>Methodology</a>
          </li>
          <li>
            Raw bundle files: <a href="bundle/manifest.json">manifest.json</a>,{" "}
            <a href="bundle/ledger/chain.json">ledger/chain.json</a>
          </li>
        </ul>
      </Section>

      <Section title="License and attribution">
        <p class="text-muted text-sm">From the published bundle files NOTICE.md and ATTRIBUTION.md.</p>
        {notices.status === "loading" && <p>Reading the notices.</p>}
        {notices.status === "error" && (
          <p role="alert">The notices could not be read from the bundle: {notices.message}</p>
        )}
        {notices.status === "ok" && (
          <div class="mt-2 grid gap-4 md:grid-cols-2">
            <div class="border border-line bg-panel p-4 text-sm">
              <NoticeText markdown={notices.notice} />
            </div>
            <div class="border border-line bg-panel p-4 text-sm">
              <NoticeText markdown={notices.attribution} />
            </div>
          </div>
        )}
      </Section>
    </article>
  );
}

function LedgerLine({ summary }: { summary: SummaryState }) {
  if (summary.status === "loading") return <p class="mt-2">Reading the public bundle.</p>;
  if (summary.status === "error") {
    return (
      <p class="mt-2" role="alert">
        The public bundle could not be read: {summary.message}
      </p>
    );
  }
  const { recordCount, facts } = summary.summary;
  return (
    <p class="mt-2">
      The published ledger holds <span class="font-mono">{recordCount}</span>{" "}
      {recordCount === 1 ? "record" : "records"}; the newest was written at{" "}
      <span class="font-mono">{facts.asOf}</span>.
    </p>
  );
}
