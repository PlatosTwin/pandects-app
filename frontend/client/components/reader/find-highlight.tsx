import type { ReactNode } from "react";
import { escapeRegExp } from "@/lib/text-utils";
import { matchAnyDash, sourceMatches, typedText } from "@/lib/normalized-matches";
import { markedSlice, searchMark, type Hit } from "./search-highlights";

/** DOM contract between the highlighter and the find panel. */
export const FIND_HIT_ATTR = "data-find-hit";
export const FIND_CONTINUATION_ATTR = "data-find-continuation";
export const FIND_CURRENT_ATTR = "data-find-current";

// Use the same theme tokens in the swatches and the document. The current hit
// gets an outline as well, so it remains distinct without relying on color.
export const findColors = {
  Gold: { dot: "bg-chart-3", mark: "bg-chart-3/30" },
  Blue: { dot: "bg-chart-1", mark: "bg-chart-1/25" },
  Mint: { dot: "bg-chart-2", mark: "bg-chart-2/25" },
  Rose: { dot: "bg-chart-4", mark: "bg-chart-4/25" },
  Violet: { dot: "bg-chart-6", mark: "bg-chart-6/25" },
  Orange: { dot: "bg-chart-8", mark: "bg-chart-8/25" },
};
export type FindColor = keyof typeof findColors;
export const findColorNames = Object.keys(findColors) as FindColor[];

export interface FindTerm {
  id: number;
  query: string;
  color: FindColor;
}

export type FindPattern = FindTerm & { regex: RegExp };

/**
 * Case-insensitive matcher for a find query. Runs of whitespace in the query
 * match any whitespace run in the text, so "material adverse" still matches
 * across a line break. A hyphen matches a printed dash, and sourceMatches lets
 * a straight quote match a curly one. Returns null for a blank query.
 */
export function buildFindRegex(query: string): RegExp | null {
  const trimmed = typedText(query).trim();
  if (!trimmed) return null;
  const pattern = trimmed
    .split(/\s+/)
    .map((word) => matchAnyDash(escapeRegExp(word)))
    .join("\\s+");
  return new RegExp(pattern, "gi");
}

export function buildFindPatterns(terms?: readonly FindTerm[]): FindPattern[] | null {
  const patterns: FindPattern[] = [];
  for (const term of terms ?? []) {
    const regex = buildFindRegex(term.query);
    if (regex) patterns.push({ ...term, regex });
  }
  return patterns.length ? patterns : null;
}

export type FindHit = Pick<FindTerm, "id" | "color"> & {
  start: number;
  end: number;
  continuation?: boolean;
  /** Also covers a hit of the search that led here, which the match arrows look for. */
  searched?: boolean;
};

/** Find the active term first. Later terms can only occupy unmarked gaps. */
export function findRanges(text: string, patterns: FindPattern[]): FindHit[] {
  let hits: FindHit[] = [];
  for (const { id, color, regex } of patterns) {
    const next: FindHit[] = [];
    let cursor = 0;
    const searchGap = (end: number) => {
      if (end <= cursor) return;
      for (const match of sourceMatches(text.slice(cursor, end), regex)) {
        const start = cursor + match.index;
        next.push({ start, end: start + match[0].length, id, color });
      }
    };
    for (const hit of hits) {
      searchGap(hit.start);
      next.push(hit);
      cursor = hit.end;
    }
    searchGap(text.length);
    hits = next;
  }
  return hits;
}

export function renderFindHighlights(text: string, patterns: FindPattern[] | null): ReactNode {
  return patterns ? renderFindRanges(text, findRanges(text, patterns)) : text;
}

export function renderFindRanges(text: string, hits?: FindHit[]): ReactNode {
  return hits?.length ? markedSlice(text, hits, 0, text.length, findMark) : text;
}

/** One mark for a hit, or for the part of it inside a link or defined term. */
function findMark({ id, color, start, continuation, searched }: FindHit, from: number, content: string) {
  return (
    <mark
      key={from}
      data-find-hit={id}
      data-find-continuation={continuation || from > start || undefined}
      data-search-hit={searched || undefined}
      className={findColors[color].mark + " rounded-sm text-foreground data-find-current:outline-2 data-find-current:outline-foreground"}
    >
      {content}
    </mark>
  );
}

/** Find hits win. Hits of the originating search fill the gaps they leave. */
export function combineHits(found: FindHit[] | undefined, searched: Hit[] | undefined): (FindHit | Hit)[] | undefined {
  if (!found?.length || !searched?.length) return found?.length ? found : searched;
  const all: (FindHit | Hit)[] = found.map((hit) => ({
    ...hit,
    searched: searched.some(({ start, end }) => start < hit.end && end > hit.start),
  }));
  for (const { start, end } of searched) {
    let cursor = start;
    for (const hit of found) {
      if (hit.end <= cursor) continue;
      if (hit.start >= end) break;
      if (hit.start > cursor) all.push({ start: cursor, end: hit.start });
      cursor = hit.end;
    }
    if (cursor < end) all.push({ start: cursor, end });
  }
  return all.sort((a, b) => a.start - b.start);
}

export function readerMark(hit: FindHit | Hit, from: number, content: string) {
  return "id" in hit ? findMark(hit, from, content) : searchMark(hit, from, content);
}
