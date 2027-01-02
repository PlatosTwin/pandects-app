import type { ReactNode } from "react";
import { Download, MoreHorizontal, X } from "lucide-react";
import { Button } from "@/components/ui/button";
import { Checkbox } from "@/components/ui/checkbox";
import { ReferenceLink } from "@/components/ui/reference-link";
import {
  DropdownMenu,
  DropdownMenuContent,
  DropdownMenuItem,
  DropdownMenuTrigger,
} from "@/components/ui/dropdown-menu";
import { Tooltip, TooltipContent, TooltipTrigger } from "@/components/ui/tooltip";
import { ErrorState, EmptyState } from "@/components/StateMessage";
import { textLinkClass } from "@/components/ui/text-link";
import { csvExportLimit } from "@/lib/csv-export";
import { formatNumber } from "@/lib/format-utils";
import { useFocusThroughLoading } from "@/hooks/use-focus-through-loading";
import { returnFocusToSection } from "@/lib/restore-focus";
import { TAX_COMPARE_MAX, TAX_COMPARE_MIN } from "@/lib/tax-compare-handoff";
import { cn } from "@/lib/utils";
import type { SearchMode } from "@shared/search";
import { MODE_NOUNS } from "./search-ui";

export interface SearchResultsPanelProps {
  mode: SearchMode;
  hasSearched: boolean;
  isSearching: boolean;
  isPaused: boolean;
  /** The visible rows belong to a different search than the active filters. */
  resultsStale: boolean;
  /** The search has been running for a while (shows "Still searching…"). */
  isSlow: boolean;
  /** A commit is in flight and no rows from any earlier commit are on screen. */
  isFirstLoad: boolean;
  error: unknown;
  errorTitle?: string;
  errorBody?: string;
  onRetry?: () => void;
  onFirstPage?: () => void;
  signInHref: string;
  totalCount: number;
  totalCountIsApproximate: boolean;
  totalUnavailable?: boolean;
  resultsLength: number;
  currentPage: number;
  totalPages: number;
  /** Mobile "Filters (n)" button (opens the sheet). */
  mobileFilters: ReactNode;
  /** Sort + density controls. */
  sortControls: ReactNode;
  /** Active filter chips with the one Clear all. */
  chips: ReactNode;
  /** Page-level select-all (sections and tax; the deals table has its own). */
  selectPage?: { checked: boolean | "indeterminate"; onToggle: () => void; label: string };
  isAnonymous: boolean;
  beyondGuestLimit?: boolean;
  onDownloadAll: () => void;
  selectedSize: number;
  onDownloadSelected: () => void;
  onClearSelection: () => void;
  /** Tax mode: compare the selected clauses. */
  onCompare?: () => void;
  emptyState: ReactNode;
  /** Added to the "no matches" message, for example about the clause-type filter. */
  noMatchesNote?: string | null;
  /** Shown above the rows, for example that clause-type labels cover part of the agreements. */
  coverageNote?: string | null;
  results: ReactNode;
  pagination: ReactNode;
  skeleton: ReactNode;
}

function countText(mode: SearchMode, total: number, approximate: boolean): string {
  const noun = total === 1 ? MODE_NOUNS[mode].one : MODE_NOUNS[mode].many;
  return `${approximate ? "about " : ""}${formatNumber(total)} ${noun}`;
}

function SelectionBar({
  mode,
  selectedSize,
  onDownloadSelected,
  onClearSelection,
  onCompare,
}: Pick<SearchResultsPanelProps, "mode" | "selectedSize" | "onDownloadSelected" | "onClearSelection" | "onCompare">) {
  const compareDisabled = selectedSize < TAX_COMPARE_MIN || selectedSize > TAX_COMPARE_MAX;
  const compareHint =
    selectedSize < TAX_COMPARE_MIN
      ? `Select at least ${TAX_COMPARE_MIN} clauses to compare.`
      : `Compare up to ${TAX_COMPARE_MAX} clauses at once.`;
  return (
    <div
      ref={returnFocusToSection}
      role="region"
      aria-label="Selected results"
      className="pointer-events-none sticky bottom-4 z-30 mt-4 flex justify-center px-2 pb-[env(safe-area-inset-bottom)]"
    >
      <div className="pointer-events-auto flex max-w-full flex-wrap items-center gap-2 rounded-xl border border-border bg-popover/95 px-3 py-2 shadow-overlay supports-backdrop-filter:bg-popover/80 supports-backdrop-filter:backdrop-blur-sm">
        <span className="px-1 text-sm font-medium text-foreground" aria-live="polite">
          {selectedSize} selected
        </span>
        <Button size="sm" variant="outline" className="h-9 gap-1.5" onClick={onDownloadSelected}>
          <Download className="h-4 w-4" aria-hidden="true" />
          Download CSV
        </Button>
        {mode === "tax" && onCompare ? (
          <Tooltip>
            <TooltipTrigger asChild>
              <span>
                <Button size="sm" className="h-9" onClick={onCompare} disabled={compareDisabled}>
                  Compare ({selectedSize})
                </Button>
              </span>
            </TooltipTrigger>
            {compareDisabled ? <TooltipContent>{compareHint}</TooltipContent> : null}
          </Tooltip>
        ) : null}
        <Button
          size="sm"
          variant="ghost"
          className="h-9 w-9 p-0"
          onClick={onClearSelection}
          aria-label="Clear selection"
          title="Clear selection"
        >
          <X className="h-4 w-4" aria-hidden="true" />
        </Button>
      </div>
    </div>
  );
}

/**
 * Results column: a sticky header (count, chips, sort, overflow menu), the
 * results or a state message, bottom pagination, and a floating selection
 * bar once something is selected.
 */
export function SearchResultsPanel(props: SearchResultsPanelProps) {
  const {
    mode,
    hasSearched,
    isSearching,
    isPaused,
    resultsStale,
    isSlow,
    isFirstLoad,
    error,
    totalCount,
    totalCountIsApproximate,
    resultsLength,
    selectedSize,
  } = props;
  const panel = useFocusThroughLoading<HTMLElement>(resultsStale);
  const showRows = hasSearched && !error && !isPaused && !isFirstLoad && !props.beyondGuestLimit && resultsLength > 0;
  const limit = csvExportLimit(props.isAnonymous);
  const csvScope = !props.totalUnavailable && !totalCountIsApproximate && totalCount <= limit
    ? "all results"
    : `up to ${formatNumber(limit)} results`;
  const count = props.totalUnavailable
    ? `${countText(mode, resultsLength, false)} on this page`
    : countText(mode, totalCount, totalCountIsApproximate);
  const status = error
    ? "The search failed."
    : isPaused
      ? "Waiting for a connection"
      : isSearching && isSlow
        ? "Still searching…"
        : isFirstLoad
          ? "Searching…"
          : hasSearched ? count : "";

  return (
    <section
      ref={panel}
      id="search-results"
      tabIndex={-1}
      aria-labelledby={hasSearched ? "search-results-heading" : "search-page-title"}
      // Both the skip link and pagination land below the sticky bars.
      className="flex min-w-0 flex-1 scroll-mt-16 flex-col outline-hidden lg:scroll-mt-[calc(4rem+var(--search-bar-h,0px))]"
    >
      {/* Before a search the empty state brings its own h2. */}
      {hasSearched ? (
        <h2 id="search-results-heading" className="sr-only">
          Results
        </h2>
      ) : null}
      <div
        className={cn(
          "search-controls z-10 border-b border-border bg-background px-4 py-2 sm:px-6 lg:[position:var(--search-bar-position)] lg:top-[calc(4rem+var(--search-bar-h,0px))] lg:px-8",
          !hasSearched && !isSearching && !error && "lg:border-b-0 lg:py-0",
        )}
      >
        <div className={cn("flex flex-wrap items-center gap-x-3 gap-y-2 max-md:justify-between max-md:gap-x-1", hasSearched && "min-h-10")}>
          {props.mobileFilters}
          {props.selectPage && showRows ? (
            <Checkbox
              checked={props.selectPage.checked}
              disabled={resultsStale}
              onCheckedChange={props.selectPage.onToggle}
              aria-label={props.selectPage.label}
              className="hidden md:inline-flex"
            />
          ) : null}
          <p
            id="search-results-status"
            role="status"
            aria-live="polite"
            className={cn(
              "flex min-w-0 items-center gap-2 text-sm font-medium leading-tight tabular-nums sm:text-base",
              hasSearched && "max-md:-order-1 max-md:min-w-min max-md:flex-1 max-md:text-[13px]",
              showRows ? "tracking-tight text-vermilion" : "text-foreground",
            )}
          >
            {isSearching ? (
              <span
                className="h-4 w-4 animate-spin rounded-full border-2 border-primary border-t-transparent"
                aria-hidden="true"
              />
            ) : null}
            <span>
              {status}
              {/* The count is the same on every page. Without this, a live region stays silent. */}
              {showRows && status === count && props.totalPages > 1 ? <span className="sr-only">, page {props.currentPage}</span> : null}
            </span>
          </p>
          <div className="hidden min-w-0 flex-1 xl:block">{props.chips}</div>
          <div className={cn("ml-auto flex shrink-0 items-center gap-1", !hasSearched && "hidden")}>
            {props.sortControls}
            <DropdownMenu>
              <DropdownMenuTrigger asChild>
                <Button
                  variant="ghost"
                  size="sm"
                  className="h-11 w-9 p-0 md:h-8 md:w-8"
                  aria-label="More result actions"
                  title="More"
                >
                  <MoreHorizontal className="h-4 w-4" aria-hidden="true" />
                </Button>
              </DropdownMenuTrigger>
              <DropdownMenuContent align="end">
                <DropdownMenuItem disabled={!showRows || resultsStale} onSelect={props.onDownloadAll}>
                  <Download className="mr-2 h-4 w-4" aria-hidden="true" />
                  Download CSV ({csvScope})
                </DropdownMenuItem>
              </DropdownMenuContent>
            </DropdownMenu>
          </div>
        </div>
        {/* Keep the chips clear of the sort controls on narrower screens. */}
        <div className="mt-2 hidden empty:hidden md:block xl:hidden">{props.chips}</div>
      </div>

      <div className={cn("flex-1 px-4 pb-4 sm:px-6 lg:px-8", !showRows && !isFirstLoad && "pt-4")}>
        {!hasSearched ? (
          props.emptyState
        ) : error ? (
          <ErrorState
            error={error as { status?: number; code?: string; message?: string }}
            title={props.errorTitle}
            body={props.errorBody}
            onRetry={props.onRetry}
            signInHref={props.signInHref}
          />
        ) : isPaused ? (
          <p className="text-sm text-muted-foreground">
            Your search will resume when you're back online.
          </p>
        ) : isFirstLoad ? (
          <div aria-busy="true">
            {isSlow ? (
              <p className="mb-3 text-sm text-muted-foreground">
                Still searching… Broad searches can take up to 20 seconds.
              </p>
            ) : null}
            {props.skeleton}
          </div>
        ) : props.beyondGuestLimit ? (
          <EmptyState
            title="This page is beyond the guest search limit"
            body="Sign in to open the linked page or narrow your search."
            action={<Button asChild><a href={props.signInHref}>Sign in</a></Button>}
          />
        ) : resultsLength === 0 && props.onFirstPage ? (
          <EmptyState
            title="No results on this page"
            body="Check the first page with the same filters."
            action={<Button type="button" onClick={props.onFirstPage}>Go to first page</Button>}
          />
        ) : resultsLength === 0 ? (
          <EmptyState
            title={`No ${MODE_NOUNS[mode].many} match these filters`}
            body={["Remove a filter or try a different keyword.", props.noMatchesNote].filter(Boolean).join(" ")}
          />
        ) : (
          <>
            {props.coverageNote ? (
              <p className="py-2 text-sm text-muted-foreground">
                {props.coverageNote}{" "}
                <ReferenceLink to="/sources-methods#gaps-and-callouts" className={textLinkClass}>
                  Coverage and limitations
                </ReferenceLink>
              </p>
            ) : null}
            <div
              aria-busy={isSearching || resultsStale}
              inert={resultsStale}
              className={cn("transition-opacity", resultsStale && "opacity-60")}
            >
              {props.results}
            </div>
            <div className="mt-6" inert={resultsStale}>{props.pagination}</div>
          </>
        )}
        {selectedSize > 0 && showRows && !resultsStale ? (
          <SelectionBar
            mode={mode}
            selectedSize={selectedSize}
            onDownloadSelected={props.onDownloadSelected}
            onClearSelection={props.onClearSelection}
            onCompare={props.onCompare}
          />
        ) : null}
      </div>
    </section>
  );
}
