import {
  Suspense,
  useCallback,
  useEffect,
  useMemo,
  useRef,
  useState,
  type CSSProperties,
  type ReactElement,
} from "react";
import { useLocation, useNavigate } from "react-router-dom";
import { PanelLeftOpen, SlidersHorizontal } from "lucide-react";
import { Button } from "@/components/ui/button";
import { Sheet, SheetContent, SheetDescription, SheetTitle } from "@/components/ui/sheet";
import { ResultsToolbar, type ResultsDensity } from "@/components/search/ResultsToolbar";
import { useIsMobile } from "@/hooks/use-mobile";
import { useHydrated } from "@/hooks/use-hydrated";
import { useMediaQuery } from "@/hooks/use-media-query";
import { useAuth } from "@/hooks/use-auth";
import { useDraftOwner } from "@/hooks/use-draft-owner";
import { useFilterOptions, useFilterOptionSearch } from "@/hooks/use-filter-options";
import { describeSearchError, isSearchTimeout } from "@/hooks/use-search";
import { trackEvent } from "@/lib/analytics";
import { isApiError } from "@/lib/api/client";
import { buildLoginPathWithNext } from "@/lib/auth-next";
import { buildAgreementHref } from "@/lib/agreement-links";
import {
  indexClauseTypePaths,
  withDescendantIds,
  UNLABELED_GROUP_IDS,
  withoutNodes,
} from "@/lib/clause-type-index";
import { formatCount } from "@/lib/format-utils";
import {
  KEYWORD_SEARCH_SUPPORT,
  MAX_KEYWORD_SEARCH_PAGE,
} from "@/lib/search-configs";
import { restoreFocus } from "@/lib/restore-focus";
import { readLocalStorage, writeLocalStorage } from "@/lib/storage";
import { buildCompareHref, stashCompareClauses, unconfirmedOwner } from "@/lib/tax-compare-handoff";
import type { SearchMode } from "@shared/search";
import type { SearchResult } from "@shared/sections";
import type { TaxClauseSearchResult } from "@shared/tax-clauses";
import type { TransactionSearchResult } from "@shared/transactions";

import "./search/search.css";
import { useSearchState } from "./search/use-search-state";
import { SearchReturn, useSearchReturn } from "./search/search-return";
import { keywordHighlightPattern } from "./search/Highlight";
import { validateKeywordQuery } from "./search/keyword-query";
import {
  SearchPagination,
  SearchPaginationFallback,
  SearchResultsTable,
  SearchResultsTableFallback,
  SearchSidebar,
  SearchSidebarFallback,
  TaxClauseResultsList,
  TransactionResultsFallback,
  TransactionResultsList,
} from "./search/lazy";
import { SearchActiveFilters, useActiveChips } from "./search/SearchActiveFilters";
import { buildStarterQueries, SearchEmptyState } from "./search/SearchEmptyState";
import { SearchQueryBar } from "./search/SearchQueryBar";
import { ShareSearch } from "./search/ShareSearch";
import { SearchResultsPanel } from "./search/SearchResultsPanel";
import {
  countRailFilters,
  describeClauseTypeCoverage,
  describeEmptyClauseTypeSearch,
  describeSearch,
} from "./search/search-ui";

/** After this long a search shows "Still searching…". */
const SLOW_SEARCH_MS = 3000;
/** CSV-export telemetry per mode (stable event names). */
const EXPORT_EVENTS: Record<SearchMode, string> = {
  sections: "sections_export_click",
  tax: "tax_clauses_export_click",
  transactions: "transactions_export_click",
};

const DENSITY_STORAGE_KEY = "pandects.resultsDensity";

function readDensity(): ResultsDensity {
  return readLocalStorage(DENSITY_STORAGE_KEY) === "compact" ? "compact" : "comfy";
}

/**
 * Search page.
 *
 * - The URL is the source of truth for a shared search: an outside URL change
 *   (first load, a starter or recent-search link, back/forward) re-hydrates
 *   the draft; draft changes are written back with `replace`.
 * - Facet changes apply live after a short pause; the keyword applies on
 *   Enter / Search. Results stay on screen (dimmed) while the next page loads.
 * - Sections and Tax with nothing selected show starter queries; Deals with
 *   no filters browses every deal.
 */
export default function Search() {
  const hydrated = useHydrated();
  const { status: authStatus, user } = useAuth();
  const draftOwner = useDraftOwner();
  const mobile = useIsMobile();
  const [collapsed, setCollapsed] = useState(false);
  const workspace = useRef<HTMLDivElement>(null);
  const location = useLocation();
  const navigate = useNavigate();
  // Stored preferences load after hydration: the prerendered HTML has the
  // defaults, and reading storage in the initializer would mismatch it.
  // Until the user changes them, they are read from storage once hydrated.
  const [densityChoice, setDensity] = useState<ResultsDensity | null>(null);
  const storedDensity = useMemo<ResultsDensity>(() => (hydrated ? readDensity() : "comfy"), [hydrated]);
  const density = densityChoice ?? storedDensity;
  const [mobileFiltersOpen, setMobileFiltersOpen] = useState(false);
  const [barHeight, setBarHeight] = useState(0);
  const shortViewport = useMediaQuery("(height < 32rem)");
  const barRef = useRef<HTMLDivElement | null>(null);
  // Sticky offsets below the query bar follow its real height.
  useEffect(() => {
    const node = barRef.current;
    if (!node || typeof ResizeObserver === "undefined") return;
    const observer = new ResizeObserver(() => setBarHeight(node.offsetHeight));
    observer.observe(node);
    return () => observer.disconnect();
  }, [draftOwner]);

  const currentUrl = `${location.pathname}${location.search}`;
  const signInHref = useMemo(
    () => buildLoginPathWithNext(`${location.pathname}${location.search}${location.hash}`),
    [location.hash, location.pathname, location.search],
  );

  // --- Filter data -----------------------------------------------------------
  const filterOptions = useFilterOptions({
    enabled: hydrated,
    fields: ["target_counsels", "acquirer_counsels", "target_industries", "acquirer_industries", "clause_types"],
  });
  const loadFilterOptionSearch = useFilterOptionSearch();
  const loadTargetOptions = useCallback((q: string) => loadFilterOptionSearch("target", q), [loadFilterOptionSearch]);
  const loadAcquirerOptions = useCallback(
    (q: string) => loadFilterOptionSearch("acquirer", q),
    [loadFilterOptionSearch],
  );
  const sectionTree = filterOptions.clause_types;
  const {
    owner, active, mode, sectionSearch, dealSearch, taxSearch, filters, currentSort, sortDirection,
    editingQuery, setEditingQuery, draftRevision, recentSearches, taxTree, clauseTree, clauseTypeLabelById,
    isLoadingTaxonomy, taxTaxonomy, runSearch, patchFilters, onToggleFilterValue, clearAll, onModeChange,
    onKeywordSubmit, goToPage, changePageSize, sortResults, toggleSortDirection, onTableSort, beyondGuestLimit, resultsStale,
  } = useSearchState(sectionTree, filterOptions.isLoading);
  const returnPoint = useSearchReturn();
  const compact = mobile && active.hasSearched && !editingQuery;
  useEffect(() => {
    const root = workspace.current;
    if (!root || !compact || mobileFiltersOpen) return;
    let last = window.scrollY;
    const scroll = () => {
      const top = Math.max(0, window.scrollY);
      if (top > 64 && Math.abs(top - last) < 14) return;
      root.toggleAttribute("data-receded", top > 120 && top > last);
      last = top;
    };
    window.addEventListener("scroll", scroll, { passive: true });
    return () => {
      window.removeEventListener("scroll", scroll);
      root.removeAttribute("data-receded");
    };
  }, [compact, mobileFiltersOpen, location.search]);

  const pickerTree = useMemo(() => withoutNodes(clauseTree, UNLABELED_GROUP_IDS), [clauseTree]);
  const clauseTypePathById = useMemo(() => indexClauseTypePaths(sectionTree), [sectionTree]);

  // --- Slow-search notice --------------------------------------------------------
  const commitKey = `${mode}:${active.committed?.nonce ?? 0}`;
  const [slowCommitKey, setSlowCommitKey] = useState<string | null>(null);
  useEffect(() => {
    if (!active.isSearching) return;
    const timer = window.setTimeout(() => setSlowCommitKey(commitKey), SLOW_SEARCH_MS);
    return () => window.clearTimeout(timer);
  }, [active.isSearching, commitKey]);
  const isSlow = active.isSearching && slowCommitKey === commitKey;

  const onDensityChange = (next: ResultsDensity) => {
    setDensity(next);
    writeLocalStorage(DENSITY_STORAGE_KEY, next);
  };

  const downloadCsv = (scope: "all" | "selected") => {
    trackEvent(EXPORT_EVENTS[mode], {
      export_format: "csv",
      result_count: scope === "selected" ? active.selectedResults.size : active.totalCount,
      is_filtered: Object.values(filters).flat().length > 0,
    });
    void active.actions.downloadCSV(scope);
  };

  const onTaxCompare = () => {
    const clauses = taxSearch.results.filter((r) => taxSearch.selectedResults.has(r.id));
    const taxComparison = stashCompareClauses(clauses, undefined, {
      searchKey: location.key,
      owner: owner === undefined ? unconfirmedOwner(draftOwner) : owner,
      selected: clauses.map((clause) => clause.id),
    });
    trackEvent("tax_clauses_compare_click", { selected_count: clauses.length });
    navigate(buildCompareHref(currentUrl), { state: { taxComparison } });
  };

  // --- Derived view data -------------------------------------------------------
  const committedFilters = active.committed?.filters;
  // The searched-for types with everything below them: a result usually carries
  // a descendant of the chosen type, and that label is the one to show first.
  const committedClauseTypes = committedFilters?.clauseType;
  const preferredTypeIds = useMemo(
    () => withDescendantIds(clauseTree, committedClauseTypes ?? []),
    [clauseTree, committedClauseTypes],
  );
  const keywordApplied = Boolean(KEYWORD_SEARCH_SUPPORT[mode] && committedFilters?.text_query?.trim());
  const highlightPattern = useMemo(
    () =>
      keywordApplied
        ? keywordHighlightPattern(committedFilters?.text_query, committedFilters?.text_match_mode)
        : null,
    [keywordApplied, committedFilters?.text_query, committedFilters?.text_match_mode],
  );
  const chips = useActiveChips(filters, mode, clauseTypeLabelById, filterOptions.industry_labels);
  const railCount = countRailFilters(filters, mode);
  const isAnonymous = active.hasSearched ? active.access.tier === "anonymous" : authStatus === "anonymous";
  const starters = useMemo(() => buildStarterQueries(mode, sectionTree, taxTree), [mode, sectionTree, taxTree]);
  const startPosition = (active.currentPage - 1) * active.pageSize + 1;
  const hrefFor = (agreementUuid: string, sectionUuid?: string | null) =>
    buildAgreementHref({ agreementUuid, sectionUuid, from: currentUrl });

  const onOpenSection = (result: SearchResult, position: number) => {
    trackEvent("sections_result_click", { position, year: result.year, verified: result.verified });
  };

  const error = active.error;
  const errorStatus = isApiError(error) ? error.status : undefined;
  const isClientError = errorStatus !== undefined && errorStatus >= 400 && errorStatus < 500 && errorStatus !== 429;
  // The API rejects a bad keyword with a generic 422; explain it the way the query bar would.
  const keywordProblem =
    error && keywordApplied && committedFilters?.text_query
      ? validateKeywordQuery(committedFilters.text_query, committedFilters.text_match_mode ?? "phrase")
      : null;

  const pageSelection = (() => {
    if (mode === "transactions") return undefined;
    const selectable = mode === "tax" ? taxSearch : sectionSearch;
    const results: ReadonlyArray<{ id: string }> = selectable.results;
    if (results.length === 0) return undefined;
    const ids = results.map((r) => r.id);
    const selectedCount = ids.filter((id) => selectable.selectedResults.has(id)).length;
    return {
      checked: selectedCount === 0 ? false : selectedCount === ids.length ? true : ("indeterminate" as const),
      onToggle: selectable.actions.toggleSelectAll,
      label: `Select all ${mode === "tax" ? "tax clauses" : "sections"} on this page`,
    };
  })();

  const resultsByMode: Record<SearchMode, { skeleton: ReactElement; render: () => ReactElement }> = {
    sections: {
      skeleton: <SearchResultsTableFallback />,
      render: () => (
        <SearchResultsTable
          initialExpanded={returnPoint?.expanded}
          searchResults={sectionSearch.results}
          userId={authStatus === "authenticated" ? user?.id : undefined}
          startPosition={startPosition}
          selectedResults={sectionSearch.selectedResults}
          onToggleResultSelection={sectionSearch.actions.toggleResultSelection}
          clauseTypePathByStandardId={clauseTypePathById}
          getAgreementHref={(r) => hrefFor(r.agreement_uuid, r.section_uuid)}
          onOpenAgreement={onOpenSection}
          density={density}
          highlightPattern={highlightPattern}
          matchMode={committedFilters?.text_match_mode}
          signInHref={signInHref}
          preferredTypeIds={preferredTypeIds}
        />
      ),
    },
    tax: {
      skeleton: <SearchResultsTableFallback />,
      render: () => (
        <TaxClauseResultsList
          results={taxSearch.results}
          getAgreementHref={(r: TaxClauseSearchResult) => hrefFor(r.agreement_uuid, r.section_uuid)}
          clauseTypeLabelById={clauseTypeLabelById}
          selectedResults={taxSearch.selectedResults}
          onToggleResultSelection={taxSearch.actions.toggleResultSelection}
          density={density}
          isAnonymous={isAnonymous}
          signInHref={signInHref}
          preferredTypeIds={preferredTypeIds}
        />
      ),
    },
    transactions: {
      skeleton: <TransactionResultsFallback />,
      render: () => (
        <TransactionResultsList
          initialExpanded={returnPoint?.expanded}
          results={dealSearch.results}
          getAgreementHref={(r: TransactionSearchResult, sectionUuid?: string | null) =>
            hrefFor(r.agreement_uuid, sectionUuid)
          }
          showMatches={Boolean(
            (committedFilters?.clauseType?.length ?? 0) > 0 ||
              committedFilters?.section_uuid?.trim() ||
              keywordApplied,
          )}
          clauseTypeLabelById={clauseTypeLabelById}
          preferredTypeIds={preferredTypeIds}
          selectedResults={dealSearch.selectedResults}
          onToggleResultSelection={dealSearch.actions.toggleResultSelection}
          onToggleSelectAll={dealSearch.actions.toggleSelectAll}
          sortBy={currentSort}
          sortDirection={sortDirection}
          onSort={onTableSort}
          density={density}
          highlightPattern={highlightPattern}
        />
      ),
    },
  };
  const view = resultsByMode[mode];

  const sidebarProps = {
    mode,
    filters,
    taxTree,
    target_counsels: filterOptions.target_counsels,
    acquirer_counsels: filterOptions.acquirer_counsels,
    target_industries: filterOptions.target_industries,
    acquirer_industries: filterOptions.acquirer_industries,
    industry_labels: filterOptions.industry_labels,
    isLoadingFilterOptions: filterOptions.isLoading,
    onToggleFilterValue,
    onPatchFilters: patchFilters,
    onTextFilterChange: (field: "agreement_uuid" | "section_uuid", value: string) =>
      patchFilters({ [field]: value || undefined }),
    loadTargetOptions,
    loadAcquirerOptions,
    notice: filterOptions.error ? (
      <p role="alert" className="py-2 text-sm text-destructive">
        Some filter options couldn't load. {filterOptions.error}
        {filterOptions.canRetry ? (
          <>
            {" "}
            <button
              type="button"
              onClick={filterOptions.retry}
              disabled={filterOptions.isRetrying}
              className="font-medium underline underline-offset-2 hover:no-underline focus-visible:outline-hidden focus-visible:ring-2 focus-visible:ring-ring disabled:cursor-wait disabled:opacity-60"
            >
              {filterOptions.isRetrying ? "Retrying…" : "Try again"}
            </button>
          </>
        ) : null}
      </p>
    ) : null,
  };

  // Each button removes itself and shows the other one.
  const toggleRail = (collapse: boolean) => {
    setCollapsed(collapse);
    restoreFocus(() => workspace.current?.querySelector<HTMLElement>(`[aria-label="${collapse ? "Expand" : "Collapse"} filters"]`));
  };
  const mobileFiltersButtonRef = useRef<HTMLButtonElement>(null);
  const mobileFilters = (
    <>
    {collapsed && (
      <Button type="button" variant="ghost" size="sm" className="hidden gap-2 lg:inline-flex"
        onClick={() => toggleRail(false)} aria-label="Expand filters">
        <PanelLeftOpen aria-hidden="true" /> Filters{railCount ? ` (${railCount})` : ""}
      </Button>
    )}
    <Button
      ref={mobileFiltersButtonRef}
      type="button"
      variant={mobile ? "ghost" : "outline"}
      size="sm"
      className="h-11 gap-1.5 px-1 text-[13px] md:h-9 md:px-3 lg:hidden"
      onClick={() => setMobileFiltersOpen(true)}
      aria-haspopup="dialog"
    >
      <SlidersHorizontal className="h-4 w-4" aria-hidden="true" />
      Filters{railCount > 0 ? ` (${railCount})` : ""}
    </Button>
    </>
  );

  const keywordCapped = keywordApplied ? MAX_KEYWORD_SEARCH_PAGE : undefined;
  const pagination = hydrated ? (
    <Suspense fallback={<SearchPaginationFallback />}>
      <SearchPagination
        rowCount={active.results.length}
        totalUnavailable={active.totalUnavailable}
        currentPage={active.currentPage}
        totalPages={active.totalPages}
        pageSize={active.pageSize}
        totalCount={active.totalCount}
        totalCountIsApproximate={active.totalCountIsApproximate}
        hasNext={active.hasNext}
        hasPrev={active.hasPrev}
        onPageChange={goToPage}
        onPageSizeChange={changePageSize}
        isLoading={active.isSearching}
        isLimited={active.access.tier === "anonymous"}
        lockNavigation={mode !== "transactions"}
        signInHref={signInHref}
        maxPage={keywordCapped}
      />
    </Suspense>
  ) : (
    <SearchPaginationFallback />
  );

  // On short screens the query and results controls can fill the viewport.
  // Let them scroll away and keep the filter rail below just the site nav.
  const style = {
    "--search-bar-h": `${shortViewport ? 0 : barHeight}px`,
    "--search-bar-position": shortViewport ? "static" : "sticky",
  } as CSSProperties;

  return (
    // overflow-x-clip, not -hidden: "hidden" makes this a scroll container,
    // which stops the sticky query bar, filter rail and results header from sticking.
    <div ref={workspace} className="search-workspace w-full overflow-x-clip" style={style}>
      <SearchQueryBar
        key={draftOwner}
        ref={barRef}
        mode={mode}
        onModeChange={onModeChange}
        clauseTypes={pickerTree}
        clauseTypeLabelById={clauseTypeLabelById}
        selectedClauseTypes={filters.clauseType ?? []}
        onToggleClauseType={(id) => onToggleFilterValue("clauseType", id)}
        onClearClauseTypes={() => patchFilters({ clauseType: [] })}
        isLoadingTaxonomy={isLoadingTaxonomy}
        keyword={filters.text_query ?? ""}
        draftRevision={draftRevision}
        matchMode={filters.text_match_mode ?? "phrase"}
        keywordSupported={KEYWORD_SEARCH_SUPPORT[mode]}
        onSubmit={onKeywordSubmit}
        isSearching={active.isSearching}
        mobileSummary={active.hasSearched && !editingQuery ? describeSearch(mode, filters, clauseTypeLabelById) : null}
        onEditingChange={setEditingQuery}
        canClose={active.hasSearched}
      />
      {mode === "tax" && taxTaxonomy.error ? (
        <p role="alert" className="app-frame-bleed py-2 text-sm text-destructive">
          Couldn't load tax clause types.{" "}
          <button
            type="button"
            onClick={taxTaxonomy.retry}
            disabled={taxTaxonomy.isRetrying}
            className="font-medium underline underline-offset-2 hover:no-underline"
          >
            {taxTaxonomy.isRetrying ? "Retrying…" : "Retry tax clause types"}
          </button>
        </p>
      ) : null}

      {/* The filter rail comes first in tab order on desktop; let keyboard
          users jump past its ~60 controls. */}
      <a
        href="#search-results"
        className="sr-only z-60 rounded-md bg-background px-3 py-2 text-sm font-medium text-foreground shadow-overlay focus-visible:outline-hidden focus-visible:ring-2 focus-visible:ring-ring max-lg:hidden lg:focus:not-sr-only lg:focus:fixed lg:focus:left-4 lg:focus:top-4"
      >
        Skip to results
      </a>

      {/* A full-bleed workspace, not the app frame: the filter rail sits flush
          against the screen edge and the results take the rest. */}
      <div className="flex min-h-[calc(100vh-4rem)]">
        {collapsed ? null : hydrated ? (
          <Suspense fallback={<SearchSidebarFallback />}>
            <SearchSidebar key={draftOwner} {...sidebarProps} onCollapse={() => toggleRail(true)} />
          </Suspense>
        ) : (
          <SearchSidebarFallback />
        )}

        <SearchResultsPanel
          mode={mode}
          beyondGuestLimit={beyondGuestLimit}
          hasSearched={active.hasSearched}
          isSearching={active.isSearching}
          isPaused={active.isPaused}
          resultsStale={resultsStale}
          isSlow={isSlow}
          isFirstLoad={active.isSearching && active.results.length === 0}
          error={error}
          errorTitle={isClientError && !isSearchTimeout(error) ? "This search couldn't run" : undefined}
          errorBody={error ? (keywordProblem ?? describeSearchError(error)) : undefined}
          onRetry={isClientError && !isSearchTimeout(error) ? undefined : () => runSearch(mode, filters)}
          onFirstPage={(active.committed?.filters.page ?? 1) > 1 ? () => goToPage(1) : undefined}
          signInHref={signInHref}
          totalCount={active.totalCount}
          totalCountIsApproximate={active.totalCountIsApproximate}
          totalUnavailable={active.totalUnavailable}
          resultsLength={active.results.length}
          currentPage={active.currentPage}
          totalPages={active.totalPages}
          mobileFilters={mobileFilters}
          sortControls={
            <>
              <ResultsToolbar
                mode={mode}
                sortBy={currentSort}
                sortDirection={sortDirection}
                onSortResults={sortResults}
                onToggleSortDirection={toggleSortDirection}
                density={density}
                onDensityChange={onDensityChange}
              />
              {active.committed && (
                <ShareSearch
                  mode={mode}
                  key={active.committed.nonce}
                  disabled={resultsStale || active.isSearching || active.isPaused || !!error}
                  committed={active.committed}
                />
              )}
            </>
          }
          chips={!mobile && <SearchActiveFilters chips={chips} onRemove={patchFilters} onClearAll={clearAll} />}
          selectPage={pageSelection}
          isAnonymous={isAnonymous}
          onDownloadAll={() => downloadCsv("all")}
          selectedSize={active.selectedResults.size}
          onDownloadSelected={() => downloadCsv("selected")}
          onClearSelection={active.actions.clearSelection}
          onCompare={mode === "tax" ? onTaxCompare : undefined}
          emptyState={
            <SearchEmptyState
              mode={mode}
              starters={starters}
              recent={recentSearches}
              isLoadingStarters={isLoadingTaxonomy}
            />
          }
          noMatchesNote={describeEmptyClauseTypeSearch(filters.clauseType ?? [], clauseTypeLabelById)}
          coverageNote={describeClauseTypeCoverage(filters.clauseType ?? [])}
          skeleton={view.skeleton}
          results={hydrated ? (
            <Suspense fallback={view.skeleton}>
              <SearchReturn returnPoint={returnPoint}>{view.render()}</SearchReturn>
            </Suspense>
          ) : view.skeleton}
          pagination={pagination}
        />
      </div>

      <Sheet open={mobileFiltersOpen} onOpenChange={setMobileFiltersOpen}>
        <SheetContent
          side="bottom"
          className="flex max-h-[85dvh] flex-col gap-0 rounded-t-xl p-0"
          // The sheet opens from state, not a Radix trigger, so return focus
          // to the Filters button by hand.
          onCloseAutoFocus={(event) => {
            event.preventDefault();
            // If the viewport crossed lg while open, the button is hidden.
            const button = mobileFiltersButtonRef.current;
            if (button?.offsetParent) button.focus();
            else document.getElementById("search-results")?.focus();
          }}
        >
          <div className="flex items-center justify-between gap-3 border-b border-border px-4 py-3">
            <SheetTitle className="text-base">Filters{railCount > 0 ? ` (${railCount})` : ""}</SheetTitle>
            <SheetDescription className="sr-only">Filters apply as you change them.</SheetDescription>
            {!mobile && chips.length > 0 ? (
              <button
                type="button"
                onClick={clearAll}
                className="mr-8 text-sm font-medium text-primary hover:underline"
              >
                Clear all
              </button>
            ) : null}
          </div>
          <div className="min-h-0 flex-1 overflow-y-auto overscroll-contain">
            {mobile && chips.length > 0 && (
              <div className="border-b border-border px-4 py-3">
                <SearchActiveFilters chips={chips} onRemove={patchFilters} onClearAll={clearAll} />
              </div>
            )}
            {hydrated && mobileFiltersOpen ? (
              <Suspense fallback={<SearchSidebarFallback variant="sheet" />}>
                <SearchSidebar key={draftOwner} {...sidebarProps} variant="sheet" />
              </Suspense>
            ) : null}
          </div>
          <div className="border-t border-border p-3 pb-[calc(0.75rem+env(safe-area-inset-bottom))]">
            <Button type="button" className="h-11 w-full" onClick={() => setMobileFiltersOpen(false)}>
              {active.hasSearched && !resultsStale && !active.isSearching && !active.isPaused && !error && !active.totalUnavailable
                ? `Show ${active.totalCountIsApproximate ? "about " : ""}${formatCount(active.totalCount)} ${active.totalCount === 1 ? "result" : "results"}`
                : "Show results"}
            </Button>
          </div>
        </SheetContent>
      </Sheet>
    </div>
  );
}
