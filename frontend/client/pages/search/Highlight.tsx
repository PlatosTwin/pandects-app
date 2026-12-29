import type { SavedSpan } from "./saved-passages";
import type { ReactNode } from "react";
import type { TextMatchMode } from "@shared/search";
import { escapeRegExp, splitTextMatches } from "@/lib/text-utils";
import { expandLigatures, sourceMatches } from "@/lib/normalized-matches";

const TERM_RE = /[\p{L}\p{N}]+(?:['’][\p{L}\p{N}]+)*\*?/gu;

function termPattern(term: string): string {
  return term.endsWith("*")
    ? `${escapeRegExp(term.slice(0, -1))}[\\p{L}\\p{N}_]*`
    : escapeRegExp(term);
}

/**
 * Pattern for the spans a keyword matched, mirroring the backend: a phrase
 * matches its words in order across any punctuation; all/any-word modes
 * match each word. A trailing `*` matches a word prefix.
 */
export function keywordHighlightPattern(
  query: string | null | undefined,
  mode: TextMatchMode = "phrase",
): RegExp | null {
  const terms = (query ?? "").normalize("NFKC").match(TERM_RE) ?? [];
  if (terms.length === 0) return null;
  const body =
    mode === "phrase"
      ? terms.map(termPattern).join("[^\\p{L}\\p{N}_]+")
      : [...new Set(terms)].sort((a, b) => b.length - a.length).map(termPattern).join("|");
  return new RegExp(`(?<![\\p{L}\\p{N}_])(?:${body})(?![\\p{L}\\p{N}_])`, "giu");
}

/** Pattern for literal spans the API reports (`matched_terms`). */
export function literalTermsPattern(terms: readonly string[] | undefined): RegExp | null {
  const cleaned = [...new Set((terms ?? []).map((term) => expandLigatures(term.trim())).filter(Boolean))];
  if (cleaned.length === 0) return null;
  return new RegExp(
    cleaned.sort((a, b) => b.length - a.length).map(escapeRegExp).join("|"),
    "giu",
  );
}

/** Renders `text` with every match of `pattern` wrapped in <mark>. */
export function Highlight({ text, pattern, saved = [], offset = 0 }: {
  text: string;
  pattern: RegExp | null;
  saved?: readonly SavedSpan[];
  offset?: number;
}) {
  if ((!pattern && !saved.length) || !text) return <>{text}</>;
  const parts: ReactNode[] = [];
  let start = offset;
  for (const segment of splitTextMatches(text, pattern ? sourceMatches(text, pattern) : [])) {
    const end = start + segment.text.length;
    if (segment.hit) {
      parts.push(<mark key={start} className="search-hit font-medium">{segment.text}</mark>);
    } else {
      let pos = start;
      for (const span of saved) {
        if (span.start >= end) break;
        if (span.end <= pos) continue;
        const a = Math.max(pos, span.start);
        const b = Math.min(end, span.end);
        if (a > pos) parts.push(segment.text.slice(pos - start, a - start));
        parts.push(<span key={a} className="bg-vermilion/12">{segment.text.slice(a - start, b - start)}</span>);
        pos = b;
      }
      if (pos < end) parts.push(segment.text.slice(pos - start));
    }
    start = end;
  }
  return <>{parts}</>;
}
