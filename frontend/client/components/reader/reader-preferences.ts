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
