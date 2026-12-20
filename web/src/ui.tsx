import type { ComponentChildren } from "preact";

import type { Outcome } from "./lib/verify";

export type ChipState = Outcome | "not-run" | "running";

const CHIP_TEXT: Record<ChipState, string> = {
  pass: "PASS",
  fail: "FAIL",
  "not-run": "NOT RUN",
  running: "RUNNING",
};

const CHIP_BORDER: Record<ChipState, string> = {
  pass: "border-accent",
  fail: "border-fail",
  "not-run": "border-muted",
  running: "border-muted",
};

/** A status chip. The word carries the meaning; the border color only repeats it. */
export function Chip({ state }: { state: ChipState }) {
  return (
    <span
      class={`inline-block border ${CHIP_BORDER[state]} rounded-sm px-1.5 font-mono text-[11px] leading-5 text-ink`}
    >
      {CHIP_TEXT[state]}
    </span>
  );
}

/** A hash in mono; shortened on screen with the full value kept in the accessible name. */
export function Hash({ value, short = false }: { value: string; short?: boolean }) {
  if (!short) return <code class="font-mono break-all">{value}</code>;
  return (
    <code class="font-mono" title={value}>
      <span aria-hidden="true">{value.slice(0, 12)}</span>
      <span class="sr-only">{value}</span>
    </code>
  );
}

export function Section({ title, children }: { title: string; children: ComponentChildren }) {
  return (
    <section class="mt-8">
      <h2 class="mb-2 text-base font-semibold">{title}</h2>
      {children}
    </section>
  );
}

const URL_PATTERN = /(https:\/\/[^\s)]+)/g;

/** Text with https URLs turned into links. No HTML is interpreted. */
function Linked({ text }: { text: string }) {
  return (
    <>
      {text.split(URL_PATTERN).map((part, i) =>
        i % 2 === 1 ? (
          <a key={i} href={part}>
            {part}
          </a>
        ) : (
          part
        ),
      )}
    </>
  );
}

/**
 * Render the small Markdown subset of the bundle notices (headings, bullets, paragraphs) as
 * text. The source is the bundle file, shown as published.
 */
export function NoticeText({ markdown }: { markdown: string }) {
  const blocks: ComponentChildren[] = [];
  let items: string[] = [];
  const flush = (): void => {
    if (items.length > 0) {
      const list = items;
      blocks.push(
        <ul key={blocks.length} class="my-2 list-disc pl-5">
          {list.map((item, i) => (
            <li key={i}>
              <Linked text={item} />
            </li>
          ))}
        </ul>,
      );
      items = [];
    }
  };
  for (const line of markdown.split("\n")) {
    if (line.startsWith("- ")) {
      items.push(line.slice(2));
      continue;
    }
    flush();
    if (line.startsWith("## ")) {
      blocks.push(
        <h4 key={blocks.length} class="mt-3 font-semibold">
          {line.slice(3)}
        </h4>,
      );
    } else if (line.startsWith("# ")) {
      blocks.push(
        <h3 key={blocks.length} class="mt-4 font-semibold">
          {line.slice(2)}
        </h3>,
      );
    } else if (line.trim() !== "") {
      blocks.push(
        <p key={blocks.length} class="my-2">
          <Linked text={line} />
        </p>,
      );
    }
  }
  flush();
  return <div>{blocks}</div>;
}
