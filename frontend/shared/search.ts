import type { SearchFilters } from "./sections";

export type SearchMode = "sections" | "transactions" | "tax";

/** Only modes that submit keywords may expose them in links or restore them from a URL. */
export const KEYWORD_SEARCH_SUPPORT: Readonly<Record<SearchMode, boolean>> = {
  sections: true,
  transactions: true,
  tax: false,
};

const COMMON_SORT_FIELDS = ["year", "target", "acquirer"] as const;
const DEAL_SORT_FIELDS = [...COMMON_SORT_FIELDS, "value"] as const;
export type SortField = (typeof DEAL_SORT_FIELDS)[number];

export function sortFieldsForMode(mode: SearchMode): readonly SortField[] {
  return mode === "transactions" ? DEAL_SORT_FIELDS : COMMON_SORT_FIELDS;
}

export function parseSearchMode(value: string | null | undefined): SearchMode {
  // The page calls this mode "Deals", so a person types that in an address.
  if (value === "transactions" || value === "deals") return "transactions";
  if (value === "tax") return "tax";
  return "sections";
}

/** Keyword matching for `text_query` (backend `text_match_mode`). */
export type TextMatchMode = "phrase" | "all_terms" | "any_terms";

export function parseTextMatchMode(value: string | null | undefined): TextMatchMode {
  if (value === "all_terms") return "all_terms";
  if (value === "any_terms") return "any_terms";
  return "phrase";
}

/**
 * Filters for any search mode. `include_rep_warranty` only affects tax-clause
 * searches; the other modes ignore it. `text_query` / `text_match_mode` are the
 * keyword search (the URL carries them as `q` / `match`); only modes whose
 * config sends them (see KEYWORD_SEARCH_SUPPORT) use them.
 */
export type SearchQueryFilters = SearchFilters & {
  include_rep_warranty?: boolean;
  text_query?: string;
  text_match_mode?: TextMatchMode;
};
