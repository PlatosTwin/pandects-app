import type { ReactNode } from "react";
import { escapeRegExp, splitFindSegments } from "@/lib/text-utils";

/** DOM contract between the highlighter and the find bar. */
export const FIND_HIT_ATTR = "data-find-hit";
export const FIND_CURRENT_ATTR = "data-find-current";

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

export const findHitClassName =
  "rounded-sm bg-warning/20 px-px text-foreground ring-1 ring-warning/30 data-find-current:bg-warning data-find-current:text-warning-foreground data-find-current:ring-warning";

/** Renders `text` with every hit wrapped in `<mark data-find-hit>`. */
export function renderFindHighlights(text: string, regex: RegExp | null): ReactNode {
  if (!regex) return text;
  const segments = splitFindSegments(text, regex);
  if (segments.length === 1 && !segments[0].hit) return text;
  return segments.map((segment, index) =>
    segment.hit ? (
      <mark key={index} {...{ [FIND_HIT_ATTR]: "" }} className={findHitClassName}>
        {segment.text}
      </mark>
    ) : (
      segment.text
    ),
  );
}
