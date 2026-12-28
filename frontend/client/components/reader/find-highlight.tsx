import type { ReactElement, ReactNode } from "react";
import { escapeRegExp, splitFindSegments } from "@/lib/text-utils";

/** DOM contract between the highlighter and the find bar. */
export const FIND_HIT_ATTR = "data-find-hit";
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
 * across a line break. Returns null for a blank query.
 */
export function buildFindRegex(query: string): RegExp | null {
  const trimmed = query.trim();
  if (!trimmed) return null;
  const pattern = trimmed
    .split(/\s+/)
    .map(escapeRegExp)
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

/**
 * The selected term comes first. Only search the remaining gaps for the
 * others, so overlapping terms never duplicate text or split a navigable hit.
 */
export function renderFindHighlights(text: string, patterns: FindPattern[] | null): ReactNode {
  if (!patterns) return text;
  let parts: (string | ReactElement)[] = [text];
  let key = 0;
  for (const { id, color, regex } of patterns) {
    parts = parts.flatMap((part) => {
      if (typeof part !== "string") return [part];
      return splitFindSegments(part, regex).map((segment) =>
        segment.hit ? (
          <mark
            key={key++}
            data-find-hit={id}
            className={findColors[color].mark + " rounded-sm text-foreground data-find-current:outline-2 data-find-current:outline-foreground"}
          >
            {segment.text}
          </mark>
        ) : segment.text,
      );
    });
  }
  return key ? parts : text;
}
