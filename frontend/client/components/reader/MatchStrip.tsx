import { useCallback, useLayoutEffect, useRef } from "react";
import { Link, useLocation } from "react-router-dom";
import { ChevronLeft, ChevronRight, LoaderCircle, X } from "lucide-react";
import { Button } from "@/components/ui/button";
import { cn } from "@/lib/utils";

interface MatchStripProps {
  /** Short label of the current match, e.g. "§7.08". */
  label: string;
  /** 0-based position of the current match in `total`, or -1 when unknown. */
  index: number;
  total: number;
  hasMore?: boolean;
  load?: {
    firstPage: boolean;
    pending: boolean;
    failed: boolean;
    request: () => void;
  };
  onPrevious?: () => void;
  onNext?: () => void;
  onDismiss: () => void;
  /** Return to the originating results (single-match fallback). */
  backHref?: string | null;
  /** A jump to the match is in progress (long agreements take a moment). */
  jumping?: boolean;
  className?: string;
}

/**
 * "Matched §7.08 · 2 of 5 ‹ ›" — steps through every match of the
 * originating search in this agreement. Dismissible.
 */
export function MatchStrip({
  label,
  index,
  total,
  hasMore,
  load,
  onPrevious,
  onNext,
  onDismiss,
  backHref,
  jumping = false,
  className,
}: MatchStripProps) {
  const location = useLocation();
  const canStep = total > 1 || (total === 1 && index < 0);
  const position = (total > 1 || hasMore) && index >= 0
    ? `${index + 1} of ${total}${hasMore ? "+" : ""}`
    : null;
  const loadLabel = load?.firstPage
    ? (load.failed ? "Retry loading matches" : "Loading matches")
    : (load?.failed ? "Retry loading more matched sections" : "Load more matched sections");
  const stripRef = useRef<HTMLDivElement>(null);
  const restoreFocus = useRef(false);
  // Ref cleanup runs before removal. Only follow a control that still had
  // focus when the action changed, even if the request took several seconds.
  const watchAction = useCallback((button: HTMLButtonElement | null) => {
    if (!button) return;
    return () => {
      if (button === document.activeElement) restoreFocus.current = true;
    };
  }, []);
  useLayoutEffect(() => {
    if (!restoreFocus.current) return;
    restoreFocus.current = false;
    stripRef.current?.querySelector<HTMLElement>("[data-match-action]")?.focus({ preventScroll: true });
  });

  return (
    <div
      ref={stripRef}
      role="region"
      aria-label="Search matches in this agreement"
      className={cn(
        "flex h-11 w-full min-w-0 items-center gap-1 text-sm md:h-10 md:gap-0 md:text-[13px] md:max-w-[22rem] md:rounded-md md:border md:border-primary/20 md:bg-card md:pr-1 md:pl-2",
        className,
      )}
    >
      <span className="flex min-w-0 flex-1 items-center gap-1.5 md:gap-1" aria-live="polite" aria-atomic="true" aria-busy={jumping}>
        {load?.firstPage ? (
          <span className="truncate">{load.failed ? "Couldn’t load matches" : "Loading matches…"}</span>
        ) : (
          <>
            <span className="h-1.5 w-1.5 shrink-0 rounded-full bg-vermilion" aria-hidden="true" />
            <span className={cn("shrink-0 font-medium text-primary", hasMore ? "sr-only" : "max-[380px]:sr-only")}>
              Matched
            </span>
            <span className="min-w-0 flex-1 truncate font-medium tabular-nums text-foreground" title={label}>
              {label}
            </span>
            {position ? (
              <span className={cn("shrink-0 tabular-nums text-muted-foreground", hasMore && "max-[380px]:sr-only")}>
                · {position}
              </span>
            ) : null}
          </>
        )}
      </span>
      {total > 1 && onPrevious ? (
        <Button
          type="button"
          variant="ghost"
          size="icon"
          className="size-11 shrink-0 text-muted-foreground hover:text-foreground md:size-8"
          onClick={onPrevious}
          aria-label="Previous matched section"
        >
          <ChevronLeft aria-hidden="true" />
        </Button>
      ) : null}
      {canStep && onNext ? (
        <Button
          ref={watchAction}
          data-match-action=""
          type="button"
          variant="ghost"
          size="icon"
          className="size-11 shrink-0 text-muted-foreground hover:text-foreground md:size-8"
          onClick={onNext}
          aria-label="Next matched section"
        >
          <ChevronRight aria-hidden="true" />
        </Button>
      ) : null}
      {load ? (
        <Button
          ref={watchAction}
          data-match-action=""
          type="button"
          variant="ghost"
          size="sm"
          className="h-11 w-14 shrink-0 px-2 aria-disabled:cursor-wait md:h-8"
          onClick={load.pending ? undefined : load.request}
          aria-disabled={load.pending}
          aria-busy={load.pending}
          aria-label={loadLabel}
          title={loadLabel}
        >
          {load.pending ? (
            <LoaderCircle className="motion-safe:animate-spin" aria-hidden="true" />
          ) : load.failed ? "Retry" : "More"}
        </Button>
      ) : !canStep && backHref ? (
        <Button
          data-match-action=""
          asChild
          variant="ghost"
          size="sm"
          className="h-11 shrink-0 px-2 text-muted-foreground hover:text-foreground md:h-8"
        >
          <Link to={backHref} state={{ fromReader: location.pathname + location.search }}>
            Back to matches
          </Link>
        </Button>
      ) : null}
      <Button
        data-match-action=""
        type="button"
        variant="ghost"
        size="icon"
        className="size-11 shrink-0 text-muted-foreground hover:text-foreground md:size-8"
        onClick={onDismiss}
        aria-label="Dismiss match navigation"
      >
        <X aria-hidden="true" />
      </Button>
    </div>
  );
}
