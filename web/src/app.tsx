import { useCallback, useEffect, useRef, useState } from "preact/hooks";

import { type Screen, SCREENS, useScreen } from "./lib/route";
import { applyTheme, currentTheme, type Theme } from "./lib/theme";
import { type Fetcher, type Report, readSummary, type Summary, verifyBundle } from "./lib/verify";
import { Overview } from "./overview";
import { Chip, type ChipState, Hash } from "./ui";
import { VerifyView } from "./verify-view";

export type SummaryState =
  | { status: "loading" }
  | { status: "ok"; summary: Summary }
  | { status: "error"; message: string };

export type ReportState = { status: "not-run" } | { status: "running" } | { status: "done"; report: Report };

export const FOOTER = "Research tool. Not investment or medical advice. No order execution.";

export function chipFor(state: ReportState): ChipState {
  return state.status === "done" ? state.report.outcome : state.status;
}

export function App({ fetcher }: { fetcher: Fetcher }) {
  const screen = useScreen();
  const [summary, setSummary] = useState<SummaryState>({ status: "loading" });
  const [report, setReport] = useState<ReportState>({ status: "not-run" });
  const [menuOpen, setMenuOpen] = useState(false);
  const mainRef = useRef<HTMLElement>(null);
  const firstScreen = useRef(true);

  useEffect(() => {
    readSummary(fetcher).then(
      (value) => {
        setSummary({ status: "ok", summary: value });
      },
      (error: unknown) => {
        setSummary({ status: "error", message: error instanceof Error ? error.message : String(error) });
      },
    );
  }, [fetcher]);

  const runVerification = useCallback(() => {
    setReport({ status: "running" });
    void verifyBundle(fetcher).then((value) => {
      setReport({ status: "done", report: value });
    });
  }, [fetcher]);

  // Verification runs as soon as the Verify screen opens.
  useEffect(() => {
    if (screen.id === "verify" && report.status === "not-run") runVerification();
  }, [screen.id, report.status, runVerification]);

  // Move focus to the new screen after navigation, not on the first load.
  useEffect(() => {
    setMenuOpen(false);
    if (firstScreen.current) {
      firstScreen.current = false;
      return;
    }
    mainRef.current?.focus();
  }, [screen.id]);

  return (
    <div class="flex min-h-screen flex-col">
      <a
        href="#main"
        class="sr-only focus:not-sr-only focus:absolute focus:left-2 focus:top-2 focus:z-10 focus:bg-panel focus:px-3 focus:py-2"
        onClick={(event) => {
          event.preventDefault();
          mainRef.current?.focus();
        }}
      >
        Skip to content
      </a>
      <TopBar screen={screen} menuOpen={menuOpen} onMenu={() => { setMenuOpen((open) => !open); }} />
      <div class="flex flex-1 flex-col md:flex-row">
        <Rail screen={screen} open={menuOpen} />
        <main
          id="main"
          ref={mainRef}
          tabIndex={-1}
          class="min-w-0 flex-1 px-4 py-6 md:px-8"
          aria-labelledby="screen-title"
        >
          <div class="max-w-4xl">
            {screen.id === "overview" ? (
              <Overview fetcher={fetcher} summary={summary} />
            ) : (
              <VerifyView state={report} onRun={runVerification} />
            )}
          </div>
        </main>
      </div>
      <RunStrip summary={summary} report={report} />
      <footer class="border-t border-line px-4 py-3 text-sm text-muted md:px-8">
        <p>{FOOTER}</p>
      </footer>
    </div>
  );
}

function TopBar({ screen, menuOpen, onMenu }: { screen: Screen; menuOpen: boolean; onMenu: () => void }) {
  const [theme, setTheme] = useState<Theme>(currentTheme);
  const [copied, setCopied] = useState("");
  const next: Theme = theme === "dark" ? "light" : "dark";

  const copy = (): void => {
    navigator.clipboard.writeText(screen.command).then(
      () => {
        setCopied("Command copied");
      },
      () => {
        setCopied("Copy failed; select the command to copy it");
      },
    );
  };

  return (
    <header class="flex items-center gap-3 border-b border-line bg-panel px-4 py-2">
      <button
        type="button"
        class="border border-line px-2 py-1 font-mono text-xs md:hidden"
        aria-expanded={menuOpen}
        aria-controls="rail"
        onClick={onMenu}
      >
        Menu
      </button>
      <a href="#/" class="mr-auto font-semibold no-underline sm:mr-0">
        Systokardia
      </a>
      <div class="hidden min-w-0 flex-1 items-center gap-2 sm:flex">
        <span class="sr-only">Equivalent command:</span>
        <code class="min-w-0 overflow-x-auto whitespace-nowrap font-mono text-xs text-muted">
          {screen.command}
        </code>
        <button type="button" class="shrink-0 border border-line px-2 py-1 text-xs" onClick={copy}>
          Copy
        </button>
        <span class="sr-only" role="status">
          {copied}
        </span>
      </div>
      <button
        type="button"
        class="shrink-0 border border-line px-2 py-1 text-xs"
        aria-label={`Switch to ${next} theme`}
        onClick={() => {
          applyTheme(next);
          setTheme(next);
        }}
      >
        {theme === "dark" ? "Light" : "Dark"}
      </button>
    </header>
  );
}

function Rail({ screen, open }: { screen: Screen; open: boolean }) {
  return (
    <nav
      id="rail"
      aria-label="Screens"
      class={`${open ? "block" : "hidden"} border-b border-line bg-panel md:block md:w-52 md:border-b-0 md:border-r`}
    >
      <ul class="py-2">
        {SCREENS.map((item) => (
          <li key={item.id}>
            <a
              href={item.hash}
              aria-current={item.id === screen.id ? "page" : undefined}
              class={`flex gap-3 px-4 py-2 no-underline ${item.id === screen.id ? "bg-bg font-semibold" : ""}`}
            >
              <span class="font-mono text-xs leading-6 text-muted" aria-hidden="true">
                {item.code}
              </span>
              <span>{item.label}</span>
            </a>
          </li>
        ))}
      </ul>
    </nav>
  );
}

function RunStrip({ summary, report }: { summary: SummaryState; report: ReportState }) {
  return (
    <section aria-label="Bundle facts" class="strip sticky bottom-0 overflow-x-auto border-t border-line bg-panel px-4 py-2 md:px-8">
      {summary.status === "loading" && <span>reading the public bundle</span>}
      {summary.status === "error" && (
        <span class="flex items-center gap-3">
          <Chip state="fail" />
          <span>bundle unavailable: {summary.message}</span>
        </span>
      )}
      {summary.status === "ok" && (
        <dl class="flex items-center gap-5">
          <Fact label="schema">{summary.summary.facts.schemaVersion}</Fact>
          <Fact label="bundle">
            <Hash value={summary.summary.facts.bundleHash} short />
          </Fact>
          <Fact label="ledger tip">
            <Hash value={summary.summary.facts.ledgerTip} short />
          </Fact>
          <Fact label="as of">{summary.summary.facts.asOf}</Fact>
          <Fact label="records">{summary.summary.recordCount}</Fact>
          <Fact label="verification">
            <Chip state={chipFor(report)} />
          </Fact>
        </dl>
      )}
    </section>
  );
}

function Fact({ label, children }: { label: string; children: preact.ComponentChildren }) {
  return (
    <div class="flex items-center gap-1.5">
      <dt class="text-muted">{label}</dt>
      <dd>{children}</dd>
    </div>
  );
}
