import { useCallback, useEffect, useLayoutEffect, useMemo, useReducer, useRef, useState } from "react";
import { useLocation, useNavigationType, useSearchParams } from "react-router-dom";
import { useAuth } from "@/hooks/use-auth";
import { useDraftOwner, useResetDraftOnOwnerChange } from "@/hooks/use-draft-owner";
import { useHydrated } from "@/hooks/use-hydrated";
import { useSearch, type SortDirection, type SearchSnapshot } from "@/hooks/use-search";
import { useTaxonomy } from "@/hooks/use-taxonomy";
import { trackEvent } from "@/lib/analytics";
import { indexClauseTypeLabels } from "@/lib/clause-type-index";
import type { ClauseTypeTree } from "@/lib/clause-types";
import { DEFAULT_PAGE_SIZE } from "@/lib/constants";
import {
  DEALS_SEARCH_CONFIG,
  KEYWORD_SEARCH_SUPPORT,
  MAX_KEYWORD_SEARCH_PAGE,
  SEARCH_CONFIGS,
  SECTIONS_SEARCH_CONFIG,
  TAX_CLAUSES_SEARCH_CONFIG,
} from "@/lib/search-configs";
import { endCompareTrip } from "@/lib/tax-compare-handoff";
import { buildSearchStateParams, createEmptySearchFilters, parseSearchFilters } from "@/lib/url-params";
import {
  parseSearchMode,
  sortFieldsForMode,
  type SearchMode,
  type SearchQueryFilters,
  type SortField,
  type TextMatchMode,
} from "@shared/search";
import type { SearchFilters } from "@shared/sections";
import {
  activeKeyword,
  clearUnscopedSearches,
  describeSearch,
  filtersForModeSwitch,
  hasAnySearchFilter,
  loadRecentSearches,
  saveRecentSearch,
  type RecentSearch,
} from "./search-ui";

const EMPTY_TREE: ClauseTypeTree = {};
/** Facet edits apply on their own after this pause (see the Search page notes). */
const LIVE_APPLY_DELAY_MS = 350;
/** Changes to one search that come closer together than this update its entry instead of adding one. */
const RECENT_REFINE_WINDOW_MS = 20_000;

/** Every draft field, cleared (hydrate merges, so absent keys must be listed). */
function blankFilters(): SearchQueryFilters {
  return {
    ...createEmptySearchFilters(),
    agreement_uuid: undefined,
    section_uuid: undefined,
    text_query: undefined,
    text_match_mode: undefined,
    include_rep_warranty: undefined,
  };
}

/** The same facets on different pages or in a different order are distinct requests. */
function applyKeyFor(mode: SearchMode, snapshot: SearchSnapshot): string {
  return SEARCH_CONFIGS[mode].buildApiParams(snapshot).toString();
}

function parseSort(
  mode: SearchMode, field: string | null, direction: string | null,
): { sortBy: SortField; sortDirection: SortDirection } {
  const sortBy = sortFieldsForMode(mode).find((candidate) => candidate === field);
  if (field === "value" && !sortBy) return { sortBy: "year", sortDirection: "desc" };
  return {
    sortBy: sortBy ?? "year",
    sortDirection: direction === "asc" ? "asc" : "desc",
  };
}

/** Coordinate the shared draft, per-mode queries, recent searches and URL. */
export function useSearchState(sectionTree: ClauseTypeTree, loadingSectionTree: boolean) {
  const hydrated = useHydrated();
  const [searchParams, setSearchParams] = useSearchParams();
  const location = useLocation();
  const navigationType = useNavigationType();
  const draftOwner = useDraftOwner();
  // The prerendered HTML is the bare page's, so hydration starts from its mode;
  // the URL effect below then applies the real one.
  const [mode, setMode] = useState<SearchMode>(() =>
    parseSearchMode(hydrated ? searchParams.get("mode") : null),
  );

  // The sections search owns the draft (filters + sort) shared by every mode;
  // the other modes search that draft via performSearch({ filters, ... }).
  const sectionSearch = useSearch(SECTIONS_SEARCH_CONFIG);
  const dealSearch = useSearch(DEALS_SEARCH_CONFIG);
  const taxSearch = useSearch(TAX_CLAUSES_SEARCH_CONFIG);
  const searches = useMemo(
    () => ({ sections: sectionSearch, transactions: dealSearch, tax: taxSearch }) as const,
    [sectionSearch, dealSearch, taxSearch],
  );
  // Effects and callbacks read the latest hook state through this ref.
  const searchesRef = useRef(searches);
  useEffect(() => {
    searchesRef.current = searches;
  });
  const active = searches[mode];
  const { filters, sortBy, sortDirection } = sectionSearch;
  const { hydrateFilters, setSortBy, setSortDirection, toggleFilterValue } = sectionSearch.actions;
  const currentSort: SortField = sortBy ?? "year";

  const [editingQuery, setEditingQuery] = useState(false);
  // Navigation and Clear all replace an unsent draft even when both searches have no keyword.
  const [draftRevision, resetDraft] = useReducer((revision: number) => revision + 1, 0);
  useResetDraftOnOwnerChange(() => {
    taxSearch.actions.clearSelection();
    // A new owner can keep the visible search, but switching modes must
    // never bring back the previous owner's hidden fields.
    if (!KEYWORD_SEARCH_SUPPORT[mode] && filters.text_query) {
      hydrateFilters({ text_query: undefined, text_match_mode: undefined });
    }
    if (mode !== "tax" && filters.include_rep_warranty !== undefined) {
      hydrateFilters({ include_rep_warranty: undefined });
    }
  });
  const { status, user } = useAuth();
  // A pending session is not a guest. Never show or save its query under another identity.
  const owner = !hydrated || status === "loading" ? undefined : status === "anonymous" ? null : user?.id;
  const history = useMemo(() => owner === undefined ? null : {
    owner, items: loadRecentSearches(owner),
  }, [owner]);
  const [saved, setSaved] = useState<{ history: typeof history; items: RecentSearch[] } | null>(null);
  const recentSearches = saved?.history === history ? saved.items : history?.items ?? [];
  const recording = useRef({ history, lastRecordAt: 0, keyword: "" });
  useEffect(clearUnscopedSearches, []);
  useLayoutEffect(() => {
    recording.current = { history, lastRecordAt: 0, keyword: "" };
    // Invalidate callbacks from a hidden or replaced account immediately.
    return () => { recording.current.history = null; };
  }, [history]);

  const taxTaxonomy = useTaxonomy({ kind: "tax", enabled: hydrated && mode === "tax" });
  const taxTree = taxTaxonomy.taxonomyTree ?? EMPTY_TREE;
  const clauseTree = mode === "tax" ? taxTree : sectionTree;
  const isLoadingTaxonomy = mode === "tax" ? taxTaxonomy.isLoading : loadingSectionTree;
  const clauseTypeLabelById = useMemo(() => indexClauseTypeLabels(clauseTree), [clauseTree]);

  // --- Committing searches -----------------------------------------------------
  const appliedKeyRef = useRef<Record<SearchMode, string | null>>({
    sections: null,
    transactions: null,
    tax: null,
  });

  const activateMode = useCallback((next: SearchMode) => {
    const { sections } = searchesRef.current;
    // Cancel the pending request when leaving Sections.
    if (next !== "sections" && (sections.isSearching || sections.isPaused)) {
      sections.actions.clearResults();
      appliedKeyRef.current.sections = null;
    }
    Object.values(searchesRef.current).forEach((search) => search.actions.clearSelection());
    setMode(next);
  }, []);

  const runSearch = useCallback(
    (
      targetMode: SearchMode,
      nextFilters: SearchQueryFilters,
      options: {
        source?: "action" | "url";
        sortBy?: SortField;
        sortDirection?: SortDirection;
        select?: readonly string[];
      } = {},
    ) => {
      const nextSortBy = options.sortBy ?? currentSort;
      const nextDirection = options.sortDirection ?? sortDirection;
      const snapshot = { filters: nextFilters, sortBy: nextSortBy, sortDirection: nextDirection };
      appliedKeyRef.current[targetMode] = applyKeyFor(targetMode, snapshot);
      void searchesRef.current[targetMode].actions.performSearch({
        ...snapshot,
        markAsSearched: options.source !== undefined,
        select: options.select,
      });
      // Back and shared links can replay a different account's query. Run
      // those searches as usual, but record only this user's actions.
      if (history && history === recording.current.history && options.source === "action" && hasAnySearchFilter(nextFilters, targetMode)) {
        const params = buildSearchStateParams({
          filters: { ...nextFilters, page: 1 },
          mode: targetMode,
          sortBy: nextSortBy,
          sortDirection: nextDirection,
        });
        const now = Date.now();
        const keyword = activeKeyword(nextFilters, targetMode);
        // A different keyword is another search, however soon it follows.
        const refine = keyword === recording.current.keyword &&
          now - recording.current.lastRecordAt < RECENT_REFINE_WINDOW_MS;
        recording.current = { history, lastRecordAt: now, keyword };
        const entry: RecentSearch = {
          search: params.toString(),
          label: describeSearch(targetMode, nextFilters, clauseTypeLabelById),
          mode: targetMode,
        };
        setSaved({ history, items: saveRecentSearch(history.owner, entry, { replaceNewest: refine }) });
      }
    },
    [currentSort, sortDirection, clauseTypeLabelById, history],
  );

  // --- URL <-> state -----------------------------------------------------------
  const lastUrlRef = useRef<string | null>(null);
  const skipUrlWriteRef = useRef(false);

  // Hydrate from the URL when it changes from outside (not from our own write).
  useEffect(() => {
    const current = searchParams.toString();
    if (current === lastUrlRef.current) return;
    lastUrlRef.current = current;
    skipUrlWriteRef.current = true;

    const nextMode = parseSearchMode(searchParams.get("mode"));
    const parsed = parseSearchFilters(searchParams);
    const nextFilters: SearchQueryFilters = {
      ...blankFilters(),
      ...parsed,
      page: parsed.page ?? 1,
      page_size: parsed.page_size ?? DEFAULT_PAGE_SIZE,
    };
    const sort = parseSort(nextMode, searchParams.get("sort_by"), searchParams.get("sort_direction"));
    hydrateFilters(nextFilters);
    setSortBy(sort.sortBy);
    setSortDirection(sort.sortDirection);
    activateMode(nextMode);
    setEditingQuery(false);
    resetDraft();

    const shouldSearch =
      nextMode === "transactions" || searchParams.has("page") || hasAnySearchFilter(nextFilters, nextMode);
    const compared = endCompareTrip({
      historyKey: navigationType === "POP" ? location.key : null,
      fromComparison: location.state?.fromComparison,
      owner: draftOwner,
    });
    if (shouldSearch) {
      runSearch(nextMode, nextFilters, { source: "url", select: compared, ...sort });
    } else {
      appliedKeyRef.current[nextMode] = applyKeyFor(nextMode, { filters: nextFilters, ...sort });
      searchesRef.current[nextMode].actions.clearResults();
    }
    // runSearch and the arrival (location, account) are read at URL-change time only.
    // eslint-disable-next-line react-hooks/exhaustive-deps
  }, [searchParams, hydrateFilters, setSortBy, setSortDirection, activateMode]);

  // Write the draft back to the URL.
  useEffect(() => {
    if (skipUrlWriteRef.current) {
      // The hydration pass still sees the previous draft; skip it once.
      skipUrlWriteRef.current = false;
      return;
    }
    const params = buildSearchStateParams({
      filters,
      mode,
      sortBy: currentSort,
      sortDirection,
    });
    // An unfiltered first page is distinct from the Sections or Tax starter screen.
    if (active.hasSearched && mode !== "transactions" && !hasAnySearchFilter(filters, mode)) {
      params.set("page", String(filters.page));
    }
    const next = params.toString();
    if (next !== searchParams.toString()) {
      lastUrlRef.current = next;
      setSearchParams(next, { replace: true });
    }
  }, [filters, mode, currentSort, sortDirection, active.hasSearched, searchParams, setSearchParams]);

  const applyKey = useMemo(
    () => applyKeyFor(mode, { filters, sortBy: currentSort, sortDirection }),
    [mode, filters, currentSort, sortDirection],
  );
  // Facets change the URL before the debounce commits them. Guard old rows
  // through that delay and the fetch. Unsubmitted keywords stay in the bar.
  const resultsStale = useMemo(
    () => active.isPlaceholderData || (active.committed !== null && applyKeyFor(mode, active.committed) !== applyKey),
    [active.isPlaceholderData, active.committed, mode, applyKey],
  );

  // A shorter guest page changes the first result on every page after the first.
  // Compare the response to its request, even if the draft has since changed.
  const requested = active.committed?.filters;
  const requestedPage = requested?.page ?? 1;
  const requestedSize = requested?.page_size ?? DEFAULT_PAGE_SIZE;
  const offset = (requestedPage - 1) * requestedSize;
  const guestPage =
    active.access.tier === "anonymous" &&
    requestedPage > 1 && active.pageSize < requestedSize && active.currentPage === requestedPage &&
    !active.isPaused && !active.isPlaceholderData && !active.error &&
    Number.isSafeInteger(offset)
      ? Math.floor(offset / active.pageSize) + 1
      : null;
  // Only Deals allows guest pagination. Keep other links intact for sign-in.
  const beyondGuestLimit = guestPage !== null &&
    (mode !== "transactions" || (!!requested?.text_query && guestPage > MAX_KEYWORD_SEARCH_PAGE));
  useEffect(() => {
    if (guestPage === null || beyondGuestLimit || active.isSearching || appliedKeyRef.current[mode] !== applyKey) return;
    const next = { ...filters, page: guestPage, page_size: active.pageSize };
    hydrateFilters(next);
    runSearch(mode, next);
  }, [guestPage, beyondGuestLimit, active.isSearching, active.pageSize, applyKey, filters, hydrateFilters, mode, runSearch]);

  // Live apply: once the draft differs from what this mode last searched,
  // search it (or, with nothing selected in Sections/Tax, show the starters).
  // Keep the draft's original owner even if an account check suspends the
  // timer and React restarts its effect after a different user signs in.
  const pendingDraft = useRef<{ mode: SearchMode; key: string; run: typeof runSearch } | null>(null);
  useEffect(() => {
    if (appliedKeyRef.current[mode] === applyKey) {
      pendingDraft.current = null;
      return;
    }
    if (pendingDraft.current?.key !== applyKey || pendingDraft.current.mode !== mode) {
      pendingDraft.current = { mode, key: applyKey, run: runSearch };
    }
    const applyDraft = pendingDraft.current.run;
    const timer = window.setTimeout(() => {
      if (mode !== "transactions" && !hasAnySearchFilter(filters, mode)) {
        appliedKeyRef.current[mode] = applyKey;
        searchesRef.current[mode].actions.clearResults();
        return;
      }
      applyDraft(mode, filters, { source: "action" });
    }, LIVE_APPLY_DELAY_MS);
    return () => window.clearTimeout(timer);
  }, [applyKey, mode, filters, runSearch]);

  // --- Handlers ----------------------------------------------------------------
  const patchFilters = useCallback(
    (patch: Partial<SearchQueryFilters>) => {
      Object.entries(patch).forEach(([field, value]) => {
        trackEvent("sections_filter_change", {
          filter_field: field,
          filter_value: (Array.isArray(value) ? value.join(",") : String(value ?? "")).substring(0, 50),
          current_filters: Object.keys(filters).length,
        });
      });
      hydrateFilters({ ...patch, page: 1 });
    },
    [filters, hydrateFilters],
  );

  const onToggleFilterValue = useCallback(
    (field: string, value: string) => {
      trackEvent("sections_filter_change", {
        filter_field: field,
        filter_value: value.substring(0, 50),
        current_filters: Object.keys(filters).length,
      });
      toggleFilterValue(field as keyof SearchFilters, value);
      hydrateFilters({ page: 1 });
    },
    [filters, toggleFilterValue, hydrateFilters],
  );

  const clearAll = () => {
    trackEvent("sections_filters_cleared", { filter_count: Object.values(filters).flat().length });
    resetDraft();
    hydrateFilters({ ...blankFilters(), page_size: filters.page_size });
  };

  const onModeChange = (nextMode: SearchMode) => {
    if (nextMode === mode) return;
    const next = { ...filtersForModeSwitch(filters, mode, nextMode), page: 1 };
    hydrateFilters(next);
    const sort = parseSort(nextMode, currentSort, sortDirection);
    setSortBy(sort.sortBy);
    setSortDirection(sort.sortDirection);
    // When revisiting a mode, refresh a stale page immediately instead of
    // leaving its old rows interactive until the facet debounce expires.
    const key = applyKeyFor(nextMode, { filters: next, ...sort });
    if (searches[nextMode].hasSearched && appliedKeyRef.current[nextMode] !== key) {
      if (nextMode === "transactions" || hasAnySearchFilter(next, nextMode)) {
        runSearch(nextMode, next, { source: "action", ...sort });
      } else {
        appliedKeyRef.current[nextMode] = key;
        searches[nextMode].actions.clearResults();
      }
    }
    activateMode(nextMode);
  };

  const onKeywordSubmit = (keyword: string, matchMode: TextMatchMode) => {
    const patch: Partial<SearchQueryFilters> = {
      text_query: keyword || undefined,
      text_match_mode: keyword && matchMode !== "phrase" ? matchMode : undefined,
      page: 1,
    };
    hydrateFilters(patch);
    runSearch(mode, { ...filters, ...patch }, { source: "action" });
  };

  const showPage = (patch: { page: number; page_size?: number }, keepFocus = false) => {
    hydrateFilters(patch);
    runSearch(mode, { ...filters, ...patch });
    // The count stays in view in the sticky header even at the bottom of the list.
    const results = document.getElementById("search-results");
    results?.scrollIntoView({ block: "start" });
    // The pager turns inert while the page loads, which would drop focus to the document.
    if (!keepFocus) results?.focus({ preventScroll: true });
  };

  // Carry the server's actual page size into the link so signing in keeps the same rows.
  const goToPage = (page: number, keepFocus?: boolean) => showPage({ page, page_size: active.pageSize }, keepFocus);
  const changePageSize = (pageSize: number) => showPage({ page: 1, page_size: pageSize });

  const sortResults = (field: SortField, direction: SortDirection = field === "value" ? "desc" : sortDirection) => {
    setSortBy(field);
    setSortDirection(direction);
    hydrateFilters({ page: 1 });
    runSearch(mode, { ...filters, page: 1 }, { sortBy: field, sortDirection: direction });
  };
  const toggleSortDirection = () => sortResults(currentSort, sortDirection === "asc" ? "desc" : "asc");
  const onTableSort = (field: SortField) =>
    field === currentSort
      ? toggleSortDirection()
      : sortResults(field, field === "year" || field === "value" ? "desc" : "asc");

  return {
    active, mode, sectionSearch, dealSearch, taxSearch, filters, currentSort, sortDirection, beyondGuestLimit, resultsStale,
    editingQuery, setEditingQuery, draftRevision, recentSearches, taxTree, clauseTree, clauseTypeLabelById,
    isLoadingTaxonomy, taxTaxonomy, runSearch, patchFilters, onToggleFilterValue, clearAll, onModeChange,
    onKeywordSubmit, goToPage, changePageSize, sortResults, toggleSortDirection, onTableSort,
  };
}
