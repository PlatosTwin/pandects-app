import { useInfiniteQuery, type InfiniteData } from "@tanstack/react-query";
import type { SearchAccessTier } from "@/hooks/use-search";
import { apiGet } from "@/lib/api/client";
import { keys } from "@/lib/query-keys";
import { originSearchParams, type AgreementOrigin } from "@/lib/agreement-links";
import { KEYWORD_SEARCH_SUPPORT, MAX_KEYWORD_SEARCH_PAGE } from "@/lib/search-configs";
import { KEYWORD_MATCH_URL_PARAM, KEYWORD_URL_PARAM } from "@/lib/url-params";
import { parseTextMatchMode } from "@shared/search";

/** Params the search page puts in its URL that don't belong in a scoped query. */
const NON_FILTER_PARAMS = ["mode", "sort_by", "sort_direction", "page", "page_size"];
/** A search only "matches sections" when it filters on sections (or a keyword). */
const SECTION_FILTER_PARAMS = ["standard_id", "section_uuid", KEYWORD_URL_PARAM];
const MATCH_PAGE_SIZE = 100;

export interface ReaderMatchesQuery {
  /** API path (without `v1/` prefix handling) and query string. */
  endpoint: "sections" | "tax-clauses";
  params: URLSearchParams;
}

/**
 * Builds the originating search, scoped to one agreement, or null when the
 * origin isn't a section-level search (deal-only filters, favorites, index).
 */
export function buildReaderMatchesQuery(
  origin: AgreementOrigin | null,
  agreementUuid: string,
): ReaderMatchesQuery | null {
  const source = originSearchParams(origin);
  if (!source) return null;
  const mode = source.get("mode");
  const endpoint = mode === "tax" ? "tax-clauses" : "sections";
  const keyword = source.get(KEYWORD_URL_PARAM)?.trim() ?? "";
  if (
    endpoint === "sections" &&
    !SECTION_FILTER_PARAMS.some((key) =>
      key === KEYWORD_URL_PARAM ? keyword !== "" : source.has(key),
    )
  ) {
    return null;
  }
  const params = new URLSearchParams();
  source.forEach((value, key) => {
    if (NON_FILTER_PARAMS.includes(key) || key === "agreement_uuid") return;
    // The search URL carries the keyword as `q`/`match`; the API takes
    // `text_query`/`text_match_mode`, and only in modes with keyword support.
    if (key === KEYWORD_URL_PARAM || key === KEYWORD_MATCH_URL_PARAM) return;
    // The search URL keeps tax taxonomy ids under `standard_id`; the tax
    // endpoint takes them as `tax_standard_id` (see use-tax-clauses).
    const apiKey = endpoint === "tax-clauses" && key === "standard_id" ? "tax_standard_id" : key;
    params.append(apiKey, value);
  });
  const keywordMode = endpoint === "tax-clauses" ? "tax" : "sections";
  if (keyword && KEYWORD_SEARCH_SUPPORT[keywordMode]) {
    params.set("text_query", keyword);
    const match = source.get(KEYWORD_MATCH_URL_PARAM);
    const matchMode = match ? parseTextMatchMode(match) : "phrase";
    if (matchMode !== "phrase") params.set("text_match_mode", matchMode);
  }
  params.set("agreement_uuid", agreementUuid);
  params.set("page_size", String(MATCH_PAGE_SIZE));
  if (endpoint === "sections") params.set("include_dump", "false");
  return { endpoint, params };
}

interface MatchesResponse {
  results: Array<{ section_uuid?: string | null }>;
  has_next: boolean;
  access: { tier: SearchAccessTier };
}

interface MatchPage {
  sectionUuids: string[];
  hasNext: boolean;
  canPaginate: boolean;
}

// Tax clauses can share a section, even across pages. The API's total is a
// count of rows, not a count of distinct sections in this document.
function selectMatches({ pages }: InfiniteData<MatchPage>) {
  return {
    sectionUuids: [...new Set(pages.flatMap((page) => page.sectionUuids))],
    hasMore: pages.at(-1)?.hasNext ?? false,
  };
}

/**
 * Page through matches of the originating search in this agreement by re-running
 * that search with `agreement_uuid` set. Disabled (data undefined) when the
 * origin isn't a section-level search.
 */
export function useReaderMatches(origin: AgreementOrigin | null, agreementUuid: string) {
  const query = buildReaderMatchesQuery(origin, agreementUuid);
  const queryString = query ? `${query.endpoint}?${query.params.toString()}` : null;
  return useInfiniteQuery({
    queryKey: keys.reader.matches(queryString),
    meta: { dependsOnAccess: true },
    enabled: queryString !== null,
    staleTime: 5 * 60 * 1000,
    initialPageParam: 1,
    queryFn: async ({ signal, pageParam }): Promise<MatchPage> => {
      const page = pageParam === 1 ? "" : `&page=${pageParam}`;
      const payload = await apiGet<MatchesResponse>(`v1/${queryString}${page}`, undefined, { signal });
      return {
        sectionUuids: payload.results.flatMap(({ section_uuid }) => section_uuid ? [section_uuid] : []),
        hasNext: payload.has_next,
        canPaginate: payload.access.tier !== "anonymous",
      };
    },
    getNextPageParam: (last, _pages, page) => {
      if (!last.hasNext || !last.canPaginate) return undefined;
      if (query?.params.has("text_query") && page >= MAX_KEYWORD_SEARCH_PAGE) return undefined;
      return page + 1;
    },
    select: selectMatches,
  });
}
