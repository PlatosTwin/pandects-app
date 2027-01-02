import { useEffect, useId, useRef, useState } from "react";
import { Link } from "react-router-dom";
import { cn } from "@/lib/utils";
import { formatNumber } from "@/lib/format-utils";
import { ChevronLeft, ChevronRight } from "lucide-react";
import {
  Select,
  SelectContent,
  SelectItem,
  SelectTrigger,
  SelectValue,
} from "@/components/ui/select";
import { Button } from "@/components/ui/button";

interface SearchPaginationProps {
  currentPage: number;
  totalPages: number;
  pageSize: number;
  totalCount: number;
  totalCountIsApproximate?: boolean;
  totalUnavailable?: boolean;
  rowCount?: number;
  hasNext: boolean;
  hasPrev: boolean;
  /** `keepFocus`: the user is already on the way to another control. */
  onPageChange: (page: number, keepFocus?: boolean) => void;
  onPageSizeChange: (pageSize: number) => void;
  isLoading?: boolean;
  /** Anonymous: page size is fixed (and page navigation off when `lockNavigation`). */
  isLimited?: boolean;
  /** With `isLimited`, also block page navigation (the API's "sign in for full pagination"). */
  lockNavigation?: boolean;
  /** Sign-in link for the limited-mode notice. */
  signInHref?: string;
  /** Highest page the API serves (keyword searches stop at 100). */
  maxPage?: number;
  /**
   * Accessible name for the <nav> landmark. The panel renders the pagination
   * twice (above and below the results), and landmark labels must be unique.
   */
  label?: string;
}

export function SearchPagination({
  currentPage,
  totalPages: rawTotalPages,
  pageSize,
  totalCount,
  totalCountIsApproximate = false,
  totalUnavailable = false,
  rowCount,
  hasNext: rawHasNext,
  hasPrev,
  onPageChange,
  onPageSizeChange,
  isLoading = false,
  isLimited = false,
  lockNavigation = false,
  signInHref,
  maxPage,
  label = "Search results pagination",
}: SearchPaginationProps) {
  const pageSizeOptions = [10, 25, 50, 100];
  const navigationDisabled = isLoading || (isLimited && lockNavigation);
  const totalPages = maxPage ? Math.min(rawTotalPages, maxPage) : rawTotalPages;
  const hasNext = rawHasNext && (!maxPage || currentPage < maxPage);
  const [jumpValue, setJumpValue] = useState(() => String(currentPage));
  const [syncedPage, setSyncedPage] = useState(currentPage);
  const jumpInputId = `${useId()}-jump-to-page`;

  // Keep the jump input in sync when navigation happens elsewhere
  // (page buttons, Previous/Next, a new search): adjust during render.
  if (syncedPage !== currentPage) {
    setSyncedPage(currentPage);
    setJumpValue(String(currentPage));
  }

  const sizeRef = useRef<HTMLButtonElement>(null);
  // The pager turns inert while a page loads, so the control that Tab reached
  // from the jump box loses focus. Give it back, or go to the next usable one.
  const navRef = useRef<HTMLElement>(null);
  const reachedRef = useRef<Element | null>(null);
  useEffect(() => {
    const reached = reachedRef.current;
    if (isLoading || !reached) return;
    reachedRef.current = null;
    if (document.activeElement !== document.body) return;
    const controls = Array.from(navRef.current?.querySelectorAll<HTMLButtonElement | HTMLInputElement>("button, input") ?? []);
    const start = controls.findIndex((control) => control === reached);
    controls.find((control, index) => index >= start && !control.disabled)?.focus({ preventScroll: true });
  }, [isLoading]);

  /** True when it asked for another page. */
  const commitJump = (keepFocus = false) => {
    if (navigationDisabled) return false;
    const page = parseInt(jumpValue, 10);
    if (Number.isNaN(page)) {
      // Invalid entry: reset to the current page instead of silently ignoring.
      setJumpValue(String(currentPage));
      return false;
    }
    const clamped = Math.min(Math.max(page, 1), totalPages);
    setJumpValue(String(clamped));
    if (clamped === currentPage) return false;
    onPageChange(clamped, keepFocus);
    return true;
  };

  const getVisiblePages = () => {
    const delta = 2; // Number of pages to show on each side of current page
    const range = [];
    const rangeWithDots = [];

    for (
      let i = Math.max(2, currentPage - delta);
      i <= Math.min(totalPages - 1, currentPage + delta);
      i++
    ) {
      range.push(i);
    }

    if (currentPage - delta > 2) {
      rangeWithDots.push(1, "...");
    } else {
      rangeWithDots.push(1);
    }

    rangeWithDots.push(...range);

    if (currentPage + delta < totalPages - 1) {
      rangeWithDots.push("...", totalPages);
    } else if (totalPages > 1) {
      rangeWithDots.push(totalPages);
    }

    return rangeWithDots;
  };

  const visiblePages = getVisiblePages();
  const startResult = (currentPage - 1) * pageSize + 1;
  const endResult = rowCount == null
    ? Math.min(currentPage * pageSize, totalCount)
    : startResult + rowCount - 1;
  const canJump = !totalCountIsApproximate && !totalUnavailable;

  if (rowCount === 0 || (!totalUnavailable && totalCount === 0)) {
    return null;
  }

  return (
    <div className="space-y-2">
      <nav
        ref={navRef}
        className="flex flex-col items-stretch justify-between gap-x-6 gap-y-3 sm:flex-row sm:flex-wrap sm:items-center"
        aria-label={label}
      >
        {/* Results per page selector */}
        <div className="hidden items-center gap-2 whitespace-nowrap text-sm text-muted-foreground sm:flex">
          <span>Results per page:</span>
          <Select
            value={pageSize.toString()}
            onValueChange={(value) => onPageSizeChange(parseInt(value, 10))}
            disabled={isLoading || isLimited}
          >
            <SelectTrigger ref={sizeRef} className="h-8 w-20" aria-label="Results per page">
              <SelectValue />
            </SelectTrigger>
            <SelectContent
              onCloseAutoFocus={(event) => {
                // A new size disables the button while the page loads, so it cannot take focus back.
                if (!sizeRef.current?.disabled) return;
                event.preventDefault();
                document.getElementById("search-results")?.focus({ preventScroll: true });
              }}
            >
              {pageSizeOptions.map((size) => (
                <SelectItem key={size} value={size.toString()}>
                  {size}
                </SelectItem>
              ))}
            </SelectContent>
          </Select>
        </div>

        {/* Results info. Not a live region: the results header already
          announces counts. */}
        <div className="text-sm tabular-nums text-muted-foreground">
          {formatNumber(startResult)}–{formatNumber(endResult)}
          {!totalUnavailable && ` of ${totalCountIsApproximate ? "about " : ""}${formatNumber(totalCount)}`}
        </div>

        {/* Jump to page input (desktop only) */}
        <div className="hidden items-center gap-2 whitespace-nowrap text-sm sm:flex">
          {canJump && (
            <>
              <label htmlFor={jumpInputId} className="text-muted-foreground">
                Go to:
              </label>
              <input
                id={jumpInputId}
                type="number"
                min={1}
                max={totalPages}
                value={jumpValue}
                onChange={(e) => setJumpValue(e.target.value)}
                onKeyDown={(e) => {
                  if (e.key === "Enter") {
                    commitJump();
                  }
                }}
                onBlur={({ relatedTarget }) => {
                  // The rows (the panel's aria-busy box) turn inert too, and new ones replace
                  // them, so a row cannot keep focus. The results take it instead.
                  const toRow = relatedTarget?.closest("#search-results [aria-busy]");
                  if (commitJump(!toRow) && navRef.current?.contains(relatedTarget)) {
                    reachedRef.current = relatedTarget;
                  }
                }}
                className="h-8 w-16 rounded-md border border-input bg-background px-2 text-sm text-foreground focus-visible:outline-hidden focus-visible:ring-2 focus-visible:ring-ring focus-visible:ring-offset-2 disabled:cursor-not-allowed disabled:opacity-50"
                disabled={navigationDisabled}
                aria-label="Jump to page number"
              />
            </>
          )}
          {!canJump && (
            <span className="text-muted-foreground">
              Page {formatNumber(currentPage)}
            </span>
          )}
        </div>

        {/* Pagination controls */}
        <div className="flex w-full items-center gap-2 sm:w-auto sm:gap-1">
          {/* Mobile buttons */}
          <div className="flex w-full gap-2 sm:hidden">
            <Button
              onClick={() => onPageChange(currentPage - 1)}
              disabled={!hasPrev || navigationDisabled}
              variant="outline"
              size="sm"
              className="h-11 flex-1"
              aria-label="Previous page"
            >
              <ChevronLeft className="w-4 h-4" aria-hidden="true" />
              Previous
            </Button>
            <Button
              onClick={() => onPageChange(currentPage + 1)}
              disabled={!hasNext || navigationDisabled}
              variant="outline"
              size="sm"
              className="h-11 flex-1"
              aria-label="Next page"
            >
              Next
              <ChevronRight className="w-4 h-4" aria-hidden="true" />
            </Button>
          </div>

          {/* Desktop buttons */}
          <div className="hidden items-center gap-1 sm:flex">
            <Button
              onClick={() => onPageChange(currentPage - 1)}
              disabled={!hasPrev || navigationDisabled}
              variant="ghost"
              size="sm"
              className="h-8 gap-1 px-3 text-muted-foreground hover:text-foreground"
              aria-label="Previous page"
            >
              <ChevronLeft className="w-4 h-4" aria-hidden="true" />
              <span className="hidden sm:inline">Previous</span>
            </Button>

            {/* Page numbers */}
            <div className="hidden items-center gap-1 sm:flex">
              {canJump && (
                <>
                  {visiblePages.map((page, index) => {
                    if (page === "...") {
                      return (
                        <span
                          key={`ellipsis-${index}`}
                          className="px-2 py-1 text-sm text-muted-foreground"
                          aria-hidden="true"
                        >
                          ...
                        </span>
                      );
                    }

                    const pageNumber = page as number;
                    const isActive = pageNumber === currentPage;

                    return (
                      <Button
                        key={pageNumber}
                        onClick={() => onPageChange(pageNumber)}
                        disabled={navigationDisabled}
                        variant={isActive ? "default" : "ghost"}
                        size="icon"
                        className={cn(
                          "h-8 w-8",
                          !isActive &&
                            "text-muted-foreground hover:text-foreground",
                        )}
                        aria-label={`Page ${pageNumber}`}
                        aria-current={isActive ? "page" : undefined}
                      >
                        {pageNumber}
                      </Button>
                    );
                  })}
                </>
              )}
            </div>

            <Button
              onClick={() => onPageChange(currentPage + 1)}
              disabled={!hasNext || navigationDisabled}
              variant="ghost"
              size="sm"
              className="h-8 gap-1 px-3 text-muted-foreground hover:text-foreground"
              aria-label="Next page"
            >
              <span className="hidden sm:inline">Next</span>
              <ChevronRight className="w-4 h-4" aria-hidden="true" />
            </Button>
          </div>
        </div>
      </nav>
      {isLimited && signInHref ? (
        <p className="text-xs text-muted-foreground">
          <Link
            to={signInHref}
            className="font-medium text-primary hover:underline"
          >
            Sign in
          </Link>{" "}
          {lockNavigation
            ? "to see more pages and up to 100 results per page."
            : "to show up to 100 results per page."}
        </p>
      ) : null}
    </div>
  );
}
