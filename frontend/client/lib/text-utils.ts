import { TEXT_TRUNCATION_LENGTH } from "./constants";

/**
 * Utility function to truncate text for display with tooltip info
 */
export const truncateText = (
  text: string,
  maxLength: number = TEXT_TRUNCATION_LENGTH,
) => {
  if (text.length <= maxLength) {
    return { truncated: text, needsTooltip: false };
  }
  return {
    truncated: text.substring(0, maxLength) + "...",
    needsTooltip: true,
  };
};

/** The plural that a filter's "All ..." text uses, by the filter's label. */
const FILTER_PLURALS: Record<string, string> = {
  "Target": "targets",
  "Acquirer": "acquirers",
  "Target counsel": "firms",
  "Acquirer counsel": "firms",
  "Target industry": "industries",
  "Acquirer industry": "industries",
};

export const pluralizeLabel = (label: string): string => FILTER_PLURALS[label] ?? `${label}s`;

/**
 * Format filter option for display
 * Converts underscores to spaces and uses sentence case (first letter capitalized)
 */
export const formatFilterOption = (option: string): string => {
  // Replace underscores with spaces
  let formatted = option.replace(/_/g, " ");
  
  // Sentence case: capitalize first letter only
  formatted = formatted.charAt(0).toUpperCase() + formatted.slice(1).toLowerCase();
  
  return formatted;
};

/**
 * Decode the common XML/HTML entities that show up inside attribute values
 * (e.g. titles pulled out of the agreement XML with regex).
 */
export const decodeXmlEntities = (value: string): string =>
  value.replace(
    /&(#\d+|#x[0-9a-fA-F]+|amp|lt|gt|quot|apos);/g,
    (match, entity: string) => {
      if (entity === "amp") return "&";
      if (entity === "lt") return "<";
      if (entity === "gt") return ">";
      if (entity === "quot") return '"';
      if (entity === "apos") return "'";
      if (entity[0] === "#") {
        const code =
          entity[1] === "x" || entity[1] === "X"
            ? parseInt(entity.slice(2), 16)
            : parseInt(entity.slice(1), 10);
        return Number.isFinite(code) ? String.fromCodePoint(code) : match;
      }
      return match;
    },
  );

/**
 * The spaces and zero-width characters that reader text shows as a plain space.
 * Must match the ETL reader_index enricher. Global: do not use `.test` or `.exec`.
 */
export const NON_BREAKING_CHARS_RE = /[\u00a0\u2007\u202f\u2060\ufeff]/g;

/**
 * Pluralize a word with proper handling of common rules
 */
export const pluralize = (word: string): string => {
  if (word.endsWith("y")) return word.slice(0, -1) + "ies";
  if (word.endsWith("s")) return word + "es";
  return word + "s";
};

export const escapeRegExp = (value: string): string =>
  value.replace(/[.*+?^${}()|[\]\\]/g, "\\$&");

export interface TextSegment {
  text: string;
  hit: boolean;
}

/**
 * Splits `text` into alternating plain and matching segments. Zero-length
 * matches are skipped. Always returns at least one segment.
 */
export function splitTextMatches(text: string, matches: Iterable<{ index: number; 0: string }>): TextSegment[] {
  const segments: TextSegment[] = [];
  let cursor = 0;
  for (const match of matches) {
    const start = match.index;
    const value = match[0];
    if (!value) continue;
    if (start > cursor) segments.push({ text: text.slice(cursor, start), hit: false });
    segments.push({ text: value, hit: true });
    cursor = start + value.length;
  }
  if (cursor < text.length) segments.push({ text: text.slice(cursor), hit: false });
  return segments.length > 0 ? segments : [{ text, hit: false }];
}
