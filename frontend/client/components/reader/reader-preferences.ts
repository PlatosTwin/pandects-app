import { readLocalStorage, writeLocalStorage } from "@/lib/storage";

// Storage can be unavailable (private mode, blocked site data); the reader
// then uses the defaults and a choice still applies, it just isn't remembered.

const CONTENTS_OPEN_KEY = "pandects.reader.contentsOpen";

/** Desktop Contents panel open/closed, remembered per browser. Defaults to open. */
export function readContentsOpen(): boolean {
  const stored = readLocalStorage(CONTENTS_OPEN_KEY);
  return stored === null ? true : stored === "1";
}

export function writeContentsOpen(open: boolean): void {
  writeLocalStorage(CONTENTS_OPEN_KEY, open ? "1" : "0");
}

/** Defined-term underlines: off, on for distinctive terms, or on for all (incl. "Law"). */
export type TermHighlightMode = "off" | "distinctive" | "all";

const TERM_HIGHLIGHT_KEY = "pandects.reader.terms";

export function readTermHighlightMode(): TermHighlightMode {
  const stored = readLocalStorage(TERM_HIGHLIGHT_KEY);
  return stored === "off" || stored === "all" ? stored : "distinctive";
}

export function writeTermHighlightMode(mode: TermHighlightMode): void {
  writeLocalStorage(TERM_HIGHLIGHT_KEY, mode);
}

export type AgreementTextSize = "small" | "medium" | "large";

const TEXT_SIZE_KEY = "pandects.reader.textSize";

export function readTextSize(): AgreementTextSize {
  const stored = readLocalStorage(TEXT_SIZE_KEY);
  return stored === "small" || stored === "large" ? stored : "medium";
}

export function writeTextSize(size: AgreementTextSize): void {
  writeLocalStorage(TEXT_SIZE_KEY, size);
}

export interface ReadingOptions {
  parentheticals: "normal" | "fade" | "accent";
  largePeriods: boolean;
}

const PARENTHETICALS_KEY = "pandects.reader.parentheticals";
const LARGE_PERIODS_KEY = "pandects.reader.largePeriods";

export function readReadingOptions(): ReadingOptions {
  const stored = readLocalStorage(PARENTHETICALS_KEY);
  return {
    parentheticals: stored === "fade" || stored === "accent" ? stored : "normal",
    largePeriods: readLocalStorage(LARGE_PERIODS_KEY) === "1",
  };
}

export function writeReadingOptions(options: ReadingOptions): void {
  writeLocalStorage(PARENTHETICALS_KEY, options.parentheticals);
  writeLocalStorage(LARGE_PERIODS_KEY, options.largePeriods ? "1" : "0");
}
