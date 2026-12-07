# ADR 0008: Interface stack and chart library

- Status: Proposed, with a spike before the web UI is built
- Date: 2026-12-07

Blocks P1-31 onward (PRD open question 1). Inputs: PRD (FR-I1 to I6, non-functional requirements) and the web design handoff. ADR 0009 amends points 2 and 3 for the public static mode.

## Context

Four interfaces share one core: CLI (FR-I1), TUI (FR-I2), local API (FR-I4) and a web UI (FR-I5). The web UI needs three stacked charts with one shared crosshair, event marks that must never be dropped, hatched warm-up regions, forest intervals, a histogram, light and dark parity, keyboard access and a text equivalent for each chart. Reports (G7) must be reproducible by one command on a machine with no browser. The product is an auditable research tool, so the interface must not be able to weaken the ledger or invent numbers.

## Decisions

### 1. CLI and TUI
- Typer plus Rich stay for the CLI (already in use).
- Textual for the TUI: same author and style as Rich, runs on Windows terminals, views map one to one to CLI commands. Charts in the TUI stay minimal (sparklines, tables); the ECG view proper lives in the web UI.
- Optional dependency groups: `tui`, `api`, `report`. The core install (CLI, ledger, data, validation) pulls none of them, so `pipx install systokardia` stays light and the audit surface small. CI installs all groups.

### 2. Local API
- FastAPI plus pydantic v2, served by uvicorn on 127.0.0.1 only. OpenAPI is the contract; the JSON shape follows the sample in the design handoff.
- Honesty is encoded in the schema: `ci95` is `[low, high] | null` with a `note`, warm-up values are `null`, "not run" is an explicit status, never an absent field.
- **Read-only in v0.3.** Endpoints list runs, datasets and results. Runs are created only by the CLI, so the ledger has one writer and the trial counter cannot be inflated by a browser page. The Run button in the web UI shows a copy-ready command in v0.3 and starts runs from Phase 3 if wanted. This deviates from the handoff (Run button).
- Local-service hardening, because 127.0.0.1 is not a security boundary against the browser: reject requests whose `Host` is not `127.0.0.1:<port>` or `localhost:<port>` (DNS rebinding), no permissive CORS, a random per-launch token passed by the launcher in the URL fragment and sent as a bearer header, no endpoint that takes file paths. Add tests for each.

### 3. Web UI
- Preact plus TypeScript plus Vite, Tailwind with the tokens from the handoff (IBM Plex Sans and Mono). Static build served by FastAPI. No server-side rendering, no router beyond hash routes.
- Types generated from the OpenAPI document (`openapi-typescript`); CI fails if the generated file is stale.
- The wheel ships the built assets (hatch build hook builds them in the release job), so end users need no Node. Dev and CI need Node. CI adds `npm audit` next to the existing dependency audit and pins the lockfile.

### 4. Chart library: Apache ECharts, behind one `ChartPanel` component
Why ECharts:
- One instance can hold several grids, and `axisPointer.link` joins their axes, which gives the shared crosshair without hand-written sync code.
- Accessibility is built in but off by default: `aria` needs the `AriaComponent` import and `aria.show` on, and ECharts 5 adds decal patterns as a second encoding next to color. This matches the PRD rule that nothing is carried by color alone (hatched warm-up, diamond and tick marks).
- One library covers price, duration, rolling SDNN, histogram and sparkline, so Phase 3 does not add a second charting dependency.
- Apache-2.0, no attribution banner.

Rules that apply whatever the library:
- Event series (ectopic diamonds, CUSUM ticks) are separate, unsampled series. Down-sampling (for example LTTB) applies only to the continuous lines. A mark can never be dropped by a rendering optimization.
- `null` breaks the line (no connect across gaps); warm-up is drawn as a hatched region, not as zero.
- The auto-generated aria text is supplemented by our own description built from the metrics, plus a collapsible data table per chart as the text equivalent.
- Forest intervals and the dur_s histogram are drawn from the same data contract; the forest strip may be plain SVG in a table cell if that is simpler than a chart.

Reversal trigger and swap cost: if the spike below shows frame time above 16 ms at 100k bars, or the hatched warm-up and window bracket cannot be built declaratively, switch to uPlot. Because every chart goes through `ChartPanel` (props: series, marks, regions, theme), the swap touches one component.

### 5. Report figures (case studies)
- Static figures come from matplotlib in the optional `report` group, not from the browser. `case run` must work on a machine without Node or a browser.
- Determinism: fixed rcParams, SVG output with a fixed `svg.hashsalt`, no date metadata, seeded data only. A test renders a figure twice and compares bytes.
- The web UI is exploration; the report is the record. Both read the same result files, so they cannot disagree on numbers.

## Alternatives considered

| Option | Why not (or why second) |
|---|---|
| uPlot | Tiny, fast, canvas, and cursor sync across instances exists. Closest runner-up and the named fallback. No built-in accessibility layer, so aria text and pattern fills are all custom work. |
| TradingView Lightweight Charts | Small (about 35 KB) and finance-native, supports panes. Apache-2.0 but requires attribution to TradingView on the chart. It covers price-style series only, not histogram or forest plots, so a second library would still be needed. The extra branding sits badly with a tool that already has to avoid implying third-party endorsement. |
| Recharts or visx (React SVG) | Declarative and accessible markup, but SVG per point gets slow past roughly ten thousand points and every custom mark is hand-built. |
| Observable Plot or D3 | Best for static, report-style figures; interaction and linked crosshairs are manual. Not chosen for the interactive UI. |
| Plotly | Heavy, and its hover and export defaults fight the honesty rules (auto intervals, auto smoothing options). |

## Spike before the web UI (timeboxed, about one day)

Build the ECG view screen from the design handoff using real bars only: the 619-bar sample if its provenance is confirmed real, and a 100k-bar series built from real Binance data run locally (never committed or published). Check: linked crosshair across three grids, hatched warm-up region (decal on a region, or a custom series if the decal does not apply), window bracket, unsampled event marks, theme switch without re-init flicker, frame time at 100k, keyboard focus order, generated aria text. Record results in this ADR before accepting it.

## Consequences

- Node enters CI and the release job; `npm audit` and the generated-types check are new gates.
- The API surface is small and read-only, so the ledger has one writer and the local attack surface is limited to read endpoints behind a token.
- Two rendering paths exist (ECharts for exploration, matplotlib for reports). The cost is accepted in exchange for browser-free, byte-reproducible reports.
- Extras (`tui`, `api`, `report`) add three CI install combinations to test.

## Open points

1. Read-only API and "copy command" Run button in v0.3 (deviation from the handoff).
2. Optional dependency groups instead of one install with everything.
3. Matplotlib for report figures.
4. Accept ECharts with uPlot as the named fallback, decided after the spike.
