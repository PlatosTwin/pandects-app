import type { ReactNode } from "react";
import { Link } from "react-router-dom";
import { ArrowRight } from "lucide-react";
import { Button } from "@/components/ui/button";
import { Checkbox } from "@/components/ui/checkbox";
import { cn } from "@/lib/utils";
import type { ResultsDensity } from "@/components/search/ResultsToolbar";

export interface ResultRowProps {
  selected: boolean;
  onToggleSelected: () => void;
  /** Accessible name for the row checkbox, e.g. "Select Section 7.08 from Custom Health". */
  selectLabel: string;
  /** One line of context above the title (year, parties, value, badges). */
  meta?: ReactNode;
  marginLabel?: string;
  bookmark?: ReactNode;
  title: ReactNode;
  /** Small line after the preview (e.g. taxonomy path). */
  subtitle?: ReactNode;
  /** Trailing action cluster (see RowActions). */
  actions: ReactNode;
  children?: ReactNode;
  density?: ResultsDensity;
  className?: string;
}

/**
 * The result shell shared by sections and tax clauses: selection checkbox, meta
 * line, title, body, and a consistent trailing action cluster. On phones the
 * actions move under the body; the checkbox stays visible at every width.
 */
export function ResultRow({
  selected,
  onToggleSelected,
  selectLabel,
  meta,
  marginLabel,
  bookmark,
  title,
  subtitle,
  actions,
  children,
  density = "comfy",
  className,
}: ResultRowProps) {
  return (
    <div
      data-search-row=""
      className={cn(
        "group/row -mx-3 grid grid-cols-[auto_minmax(0,1fr)] gap-x-2 px-3 transition-colors duration-150 sm:gap-x-3 @2xl/sections:grid-cols-[auto_minmax(0,1fr)_auto]",
        density === "compact" ? "py-3" : "py-5",
        selected ? "bg-primary/5 shadow-[inset_3px_0_0_0_hsl(var(--primary))]" : "hover:bg-muted/50",
        className,
      )}
    >
      <div className="row-span-2 pt-1">
        <Checkbox
          checked={selected}
          onCheckedChange={onToggleSelected}
          aria-label={selectLabel}
          className="h-5 w-5 sm:h-4 sm:w-4"
        />
      </div>
      <div className="min-w-0 wrap-anywhere">
        {meta && (
          <div className="mb-2 flex min-w-0 flex-wrap items-center gap-x-1.5 gap-y-1 text-[13px] text-muted-foreground">
            {meta}
          </div>
        )}
        <div className="grid min-w-0 max-w-[720px] items-baseline @2xl/sections:grid-cols-[4.5rem_minmax(0,1fr)]">
          {marginLabel || bookmark ? (
            <div className="mb-1 flex flex-wrap items-center gap-1 text-sm font-medium tabular-nums text-muted-foreground @2xl/sections:mb-0 @2xl/sections:flex-col @2xl/sections:items-start @2xl/sections:pr-2">
              {marginLabel && <span aria-hidden="true">{marginLabel}</span>}
              {bookmark}
            </div>
          ) : null}
          <div className="min-w-0 @2xl/sections:col-start-2">
            {title}
            {children ? <div className={density === "compact" ? "mt-1.5" : "mt-2.5"}>{children}</div> : null}
            {subtitle ? <div className="mt-2 min-w-0 text-xs text-muted-foreground">{subtitle}</div> : null}
          </div>
        </div>
      </div>
      <div className="col-start-2 mt-2 flex flex-wrap items-start gap-1 @2xl/sections:col-start-3 @2xl/sections:row-start-1 @2xl/sections:mt-0">
        {actions}
      </div>
    </div>
  );
}

/** Star · Flag · (extra) · Open, in that order, in every mode. */
export function RowActions({
  star,
  flag,
  extra,
  openHref,
  openLabel,
  onOpen,
}: {
  star: ReactNode;
  flag: ReactNode;
  extra?: ReactNode;
  openHref: string;
  /** Accessible name for the Open link. */
  openLabel: string;
  onOpen?: () => void;
}) {
  return (
    <>
      {/* Center the 44px star target on the 36/32px actions, even with tags below it. */}
      <div className="-my-1 flex shrink-0 sm:-my-1.5">{star}</div>
      <div className="[@media(hover:hover)_and_(pointer:fine)]:opacity-0 group-hover/row:opacity-100 group-focus-within/row:opacity-100">{flag}</div>
      {extra}
      <Button asChild size="sm" variant="link" className="ml-auto h-9 gap-1 px-1 sm:ml-1 sm:h-8">
        <Link to={openHref} onClick={onOpen} aria-label={openLabel}>
          Open
          <ArrowRight aria-hidden="true" />
        </Link>
      </Button>
    </>
  );
}
