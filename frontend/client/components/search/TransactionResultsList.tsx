import { useLayoutEffect, useRef, useState, type MouseEvent, type ReactNode } from "react";
import { Link } from "react-router-dom";
import { ArrowDown, ArrowRight, ArrowUp, ArrowUpDown, ChevronRight } from "lucide-react";
import { Button } from "@/components/ui/button";
import { Checkbox } from "@/components/ui/checkbox";
import { CounselNames, EntityName } from "@/components/entity/EntityName";
import { ExternalLink } from "@/components/ui/external-link";
import { FlagAsInaccurateButton } from "@/components/FlagAsInaccurateButton";
import { StarButton } from "@/components/StarButton";
import type { ResultsDensity } from "@/components/search/ResultsToolbar";
import type { SortField } from "@shared/search";
import { formatCompactCurrencyValue, formatDateValue, formatEnumValue } from "@/lib/format-utils";
import { useIsMobile } from "@/hooks/use-mobile";
import { formatIndustry } from "@/lib/naics";
import { PE_LABELS } from "@/lib/private-equity";
import { cn } from "@/lib/utils";
import type { TransactionSearchResult } from "@shared/transactions";
import { Highlight, literalTermsPattern } from "@/pages/search/Highlight";
import { cleanSnippet } from "@/pages/search/search-ui";

export interface TransactionResultsListProps {
  results: TransactionSearchResult[];
  initialExpanded?: ReadonlySet<string>;
  getAgreementHref: (result: TransactionSearchResult, focusSectionUuid?: string | null) => string;
  /** A clause type, section UUID or keyword is active, so matched sections mean something. */
  showMatches: boolean;
  /** Fallback labels (the clause taxonomy tree) for ids a matched section doesn't label. */
  clauseTypeLabelById?: Record<string, string>;
  /** Clause types searched for; a matching type is named first. */
  preferredTypeIds?: readonly string[];
  selectedResults: Set<string>;
  onToggleResultSelection: (agreementUuid: string) => void;
  onToggleSelectAll: () => void;
  sortBy: SortField;
  sortDirection: "asc" | "desc";
  /** Clicking the active column reverses the sort. */
  onSort: (field: SortField) => void;
  density?: ResultsDensity;
  /** Fallback highlight when a result carries no `matched_terms`. */
  highlightPattern?: RegExp | null;
}

const DASH = "—";

function SortHeader({
  field,
  label,
  sortBy,
  sortDirection,
  onSort,
  className,
}: {
  field: SortField;
  label: string;
  sortBy: SortField;
  sortDirection: "asc" | "desc";
  onSort: (field: SortField) => void;
  className?: string;
}) {
  const active = sortBy === field;
  const Icon = !active ? ArrowUpDown : sortDirection === "asc" ? ArrowUp : ArrowDown;
  return (
    <th
      scope="col"
      aria-sort={active ? (sortDirection === "asc" ? "ascending" : "descending") : "none"}
      className={cn(
        "px-2 py-2 text-left font-medium",
        active && "bg-muted/50 text-primary deal-sort-active",
        className,
      )}
    >
      <button
        type="button"
        onClick={() => onSort(field)}
        className={cn(
          "inline-flex items-center gap-1 rounded px-1 py-0.5 whitespace-nowrap hover:text-primary focus-visible:outline-hidden focus-visible:ring-2 focus-visible:ring-ring",
          field === "value" ? "-mr-1 flex-row-reverse" : "-ml-1",
        )}
      >
        {label}
        <Icon
          className={cn("size-3.5", !active && "deal-sort-hint")}
          aria-hidden="true"
        />
      </button>
    </th>
  );
}

function DealStatus({ status }: { status: string | null }) {
  if (!status) return DASH;
  return (
    <span className="inline-flex items-center gap-1.5 text-xs text-muted-foreground">
      <span
        aria-hidden="true"
        className={cn(
          "size-1.5 shrink-0 rounded-full bg-current",
          status === "pending" && "border border-current bg-transparent",
          status === "cancelled" && "h-px w-2 rounded-none",
        )}
      />
      {formatEnumValue(status)}
    </span>
  );
}

function Fact({ label, children }: { label: string; children: ReactNode }) {
  return (
    <div className="min-w-0">
      <dt className="text-xs text-muted-foreground">{label}</dt>
      <dd className="wrap-anywhere text-sm tabular-nums text-foreground">{children}</dd>
    </div>
  );
}

const yesNo = (value: boolean | number | null | undefined) =>
  value === null || value === undefined ? DASH : value ? "Yes" : "No";

function DealDetails({
  result,
  props,
  onPhone,
}: {
  result: TransactionSearchResult;
  props: TransactionResultsListProps;
  onPhone: boolean;
}) {
  const pattern = (terms?: string[]) => literalTermsPattern(terms) ?? props.highlightPattern ?? null;
  const showPanel = props.showMatches;
  const actions = (
    <div className="flex flex-wrap items-center gap-x-4 gap-y-2 border-border/60 md:border-t md:pt-3">
      <Button asChild size="sm">
        <Link to={props.getAgreementHref(result, showPanel ? result.matched_sections[0]?.section_uuid : null)}>
          Open agreement
        </Link>
      </Button>
      {result.url ? (
        <ExternalLink href={result.url} className="text-sm font-medium text-primary hover:underline">
          SEC filing
        </ExternalLink>
      ) : null}
      {showPanel ? null : (
        <p className="hidden text-sm text-muted-foreground md:block">
          Pick a clause type or keyword to see which sections match.
        </p>
      )}
    </div>
  );
  return (
    <div className="flex flex-col gap-4 px-3 py-4 motion-safe:animate-enter md:px-4">
      {onPhone && actions}
      {/* Facts flow into as many columns as the row is wide, so a wide screen
          fills across instead of leaving the right side empty. */}
      <div
        className={cn(
          "grid gap-6",
          showPanel && "deal-matches",
        )}
      >
        <dl className="grid grid-cols-2 gap-x-6 gap-y-3 self-start deal-facts">
          <Fact label="Filed">{formatDateValue(result.filing_date)}</Fact>
          <Fact label="Announced">{formatDateValue(result.announce_date)}</Fact>
          <Fact label="Closed">{formatDateValue(result.close_date)}</Fact>
          <Fact label="Deal type">{formatEnumValue(result.deal_type)}</Fact>
          <Fact label="Consideration">{formatEnumValue(result.transaction_consideration)}</Fact>
          <Fact label="Status">{formatEnumValue(result.deal_status)}</Fact>
          <Fact label="Attitude">{formatEnumValue(result.attitude)}</Fact>
          <Fact label="Purpose">{formatEnumValue(result.purpose)}</Fact>
          <Fact label="Target type">{formatEnumValue(result.target_type)}</Fact>
          <Fact label="Acquirer type">{formatEnumValue(result.acquirer_type)}</Fact>
          <Fact label={PE_LABELS.target_pe}>{yesNo(result.target_pe)}</Fact>
          <Fact label={PE_LABELS.acquirer_pe}>{yesNo(result.acquirer_pe)}</Fact>
          <Fact label="Cash">{formatCompactCurrencyValue(result.transaction_price_cash)}</Fact>
          <Fact label="Stock">{formatCompactCurrencyValue(result.transaction_price_stock)}</Fact>
          {/* A phone row is one disclosure button, so its names link from here. */}
          {onPhone && (
            <>
              <Fact label="Target">
                <EntityName kind="company" name={result.target?.trim() || "Unknown target"} agreement={result.agreement_uuid} />
              </Fact>
              <Fact label="Acquirer">
                <EntityName kind="company" name={result.acquirer?.trim() || "Unknown acquirer"} agreement={result.agreement_uuid} />
              </Fact>
            </>
          )}
          {result.target_counsel && (
            <Fact label="Target counsel">
              <CounselNames names={result.target_counsel} />
            </Fact>
          )}
          <div className="col-span-2">
            <Fact label="Target industry">{formatIndustry(result.target_industry, result.target_industry_label) ?? DASH}</Fact>
          </div>
          <div className="col-span-2">
            <Fact label="Acquirer industry">
              {formatIndustry(result.acquirer_industry, result.acquirer_industry_label) ?? DASH}
            </Fact>
          </div>
        </dl>
        {showPanel ? (
          <div className="min-w-0">
            <h4 className="text-sm font-semibold text-foreground">Why this matched</h4>
            {result.matched_sections.length > 0 ? (
              <>
                <ul className="mt-2 divide-y divide-border border-t border-border">
                  {result.matched_sections.map((section) => {
                    const title = section.section_title?.trim() || section.article_title?.trim() || "Matched section";
                    const preferred = props.preferredTypeIds ?? [];
                    const types = [...section.standard_id]
                      .sort((a, b) => Number(!preferred.includes(a)) - Number(!preferred.includes(b)))
                      .map((id) => section.standard_id_labels?.[id] ?? props.clauseTypeLabelById?.[id])
                      .filter(Boolean)
                      .slice(0, 2);
                    return (
                      <li key={section.section_uuid} className="wrap-anywhere py-3">
                        <Link
                          to={props.getAgreementHref(result, section.section_uuid)}
                          className="text-sm font-medium text-foreground hover:text-primary hover:underline focus-visible:outline-hidden focus-visible:ring-2 focus-visible:ring-ring"
                        >
                          {title}
                        </Link>
                        {types.length > 0 ? (
                          <div className="mt-0.5 text-xs text-muted-foreground">{types.join(" · ")}</div>
                        ) : null}
                        {section.snippet ? (
                          <p className="mt-1.5 text-sm leading-relaxed text-foreground/90">
                            <Highlight text={cleanSnippet(section.snippet)} pattern={pattern(section.matched_terms)} />
                          </p>
                        ) : null}
                      </li>
                    );
                  })}
                </ul>
                {result.match_count > result.matched_sections.length ? (
                  <p className="mt-2 text-xs text-muted-foreground">
                    Showing {result.matched_sections.length} of {result.match_count} matching sections.
                  </p>
                ) : null}
              </>
            ) : (
              <p className="mt-2 text-sm text-muted-foreground">No matched section preview for this deal.</p>
            )}
          </div>
        ) : null}
      </div>
      {!onPhone && actions}
    </div>
  );
}

const INTERACTIVE = "a,button,input,label,[role=checkbox],[role=menuitem],[data-row-ignore]";

function DealRow({
  result,
  props,
  isOpen,
  onToggle,
  onPhone,
  newYear,
  columnCount,
  showCounsel,
}: {
  result: TransactionSearchResult;
  props: TransactionResultsListProps;
  isOpen: boolean;
  onToggle: () => void;
  onPhone: boolean;
  newYear: boolean;
  columnCount: number;
  showCounsel: boolean;
}) {
  const { sortBy, showMatches } = props;
  const id = result.agreement_uuid;
  const target = result.target?.trim() || "Unknown target";
  const acquirer = result.acquirer?.trim() || "Unknown acquirer";
  const parties = `${target}, Acquirer: ${acquirer}`;
  const isSelected = props.selectedResults.has(id);
  const value = formatCompactCurrencyValue(result.transaction_price_total);
  const detailsId = `deal-details-${id}`;
  const onRowClick = (event: MouseEvent<HTMLElement>) => {
    if ((event.target as HTMLElement).closest(INTERACTIVE)) return;
    if (window.getSelection()?.toString()) return;
    onToggle();
  };

  const select = (
    <Checkbox
      checked={isSelected}
      onCheckedChange={() => props.onToggleResultSelection(id)}
      aria-label={`Select ${parties}`}
      className="block"
    />
  );
  const disclosure = {
    onClick: onToggle,
    "aria-expanded": isOpen,
    "data-expanded-result": isOpen ? id : undefined,
    "aria-controls": isOpen ? detailsId : undefined,
    "aria-label": `${isOpen ? "Hide" : "Show"} details for ${target}`,
  };
  const chevron = (
    <ChevronRight className={cn("size-4 motion-safe:transition-transform", isOpen && "rotate-90")} aria-hidden="true" />
  );
  const actions = (
    <div className="flex items-start justify-end gap-0.5" data-row-ignore>
      <StarButton
        itemType="agreement"
        itemUuid={id}
        context={{ target: result.target, acquirer: result.acquirer, filing_date: result.filing_date }}
        className="w-11 shrink-0 md:w-8 [&>div]:max-w-full"
        buttonClassName="md:size-8"
      />
      <FlagAsInaccurateButton
        source="agreement_view"
        agreement_uuid={id}
        className="size-11 sm:size-11 md:size-8 result-flag"
      />
      <Button asChild size="sm" variant="link" className="h-11 gap-1 px-2 md:h-8 md:w-8 md:px-1 deal-open">
        <Link
          to={props.getAgreementHref(result, showMatches ? result.matched_sections[0]?.section_uuid : null)}
          aria-label={`Open agreement: ${parties}`}
        >
          <span className="md:hidden">Open</span>
          <ArrowRight aria-hidden="true" />
        </Link>
      </Button>
    </div>
  );
  const rowClass = cn(
    "cursor-pointer transition-colors duration-150 hover:bg-accent/40",
    isSelected && "bg-primary/5",
    isOpen && "bg-muted/30 shadow-[inset_3px_0_0_0_hsl(var(--primary))]",
  );
  const detailClass = "bg-muted/30 shadow-[inset_3px_0_0_0_hsl(var(--primary))]";
  const details = isOpen ? <DealDetails result={result} props={props} onPhone={onPhone} /> : null;

  if (onPhone) {
    return (
      <li data-search-row="" className={cn("border-b border-border", newYear && "mt-3 border-t")}>
        <div className={cn(rowClass, "grid grid-cols-[2.75rem_minmax(0,1fr)] gap-x-2 gap-y-1 px-1 pt-4 pb-1")}>
          <button
            type="button"
            {...disclosure}
            aria-describedby={`${detailsId}-summary`}
            className="col-span-2 grid grid-cols-subgrid text-left focus-visible:outline-hidden focus-visible:ring-2 focus-visible:ring-ring"
          >
            <span className="flex flex-col items-center gap-2 text-sm tabular-nums text-muted-foreground">
              {result.year ?? DASH}
              {chevron}
            </span>
            <span className="min-w-0 wrap-anywhere">
              <span className="font-semibold">{target}</span>
              <span id={`${detailsId}-summary`} className="mt-0.5 block text-sm text-muted-foreground">
                <span aria-hidden="true">←</span>
                <span className="sr-only">{result.year} Acquirer:</span>{" "}
                {acquirer}
                <span className="mt-2 flex flex-wrap items-center gap-x-2 gap-y-1 text-foreground">
                  <span className="font-medium tabular-nums">{value}</span>
                  {result.transaction_consideration && <span>· {formatEnumValue(result.transaction_consideration)}</span>}
                  <span className="ml-auto"><DealStatus status={result.deal_status} /></span>
                </span>
              </span>
            </span>
          </button>
          <label className="flex size-11 items-center justify-center">{select}</label>
          <div className="flex flex-wrap items-center justify-between gap-x-1">
            {showMatches && (
              <span className="text-xs tabular-nums text-muted-foreground">
                {result.match_count} {result.match_count === 1 ? "match" : "matches"}
              </span>
            )}
            <div className="ml-auto">{actions}</div>
          </div>
        </div>
        {isOpen && <div id={detailsId} className={detailClass}>{details}</div>}
      </li>
    );
  }

  const sorted = "bg-muted/50 font-medium text-foreground";
  return (
    <>
      <tr
        data-search-row=""
        onClick={onRowClick}
        className={cn(
          rowClass,
          "deal-row align-middle",
          props.density === "compact" && "deal-compact",
          newYear && "deal-new-year",
        )}
      >
        <td className="pl-2 pr-1">{select}</td>
        <td className="px-0">
          <button
            type="button"
            {...disclosure}
            className="flex size-8 items-center justify-center rounded-md text-muted-foreground hover:bg-muted hover:text-foreground focus-visible:outline-hidden focus-visible:ring-2 focus-visible:ring-ring"
          >
            {chevron}
          </button>
        </td>
        <td className={cn("hidden px-1 text-muted-foreground sm:table-cell", sortBy === "year" && sorted)}>
          {result.year ?? DASH}
        </td>
        <td className={cn("wrap-anywhere px-2 font-medium", sortBy === "target" && sorted)}>
          <EntityName kind="company" name={target} agreement={id} />
        </td>
        <td className={cn("hidden wrap-anywhere px-2 md:table-cell", sortBy === "acquirer" && sorted)}>
          <EntityName kind="company" name={acquirer} agreement={id} />
        </td>
        <td className={cn("px-2 text-right whitespace-nowrap", sortBy === "value" && sorted)}>{value}</td>
        <td className="hidden wrap-anywhere px-2 text-muted-foreground deal-wide">
          {formatEnumValue(result.transaction_consideration)}
        </td>
        <td className="hidden px-2 deal-status">
          <DealStatus status={result.deal_status} />
        </td>
        {showCounsel && (
          <td className="hidden wrap-anywhere px-2 text-muted-foreground deal-wide">
            {result.target_counsel ? <CounselNames names={result.target_counsel} /> : DASH}
          </td>
        )}
        {showMatches && (
          <td className="hidden px-2 text-right sm:table-cell">
            {result.match_count > 0 ? result.match_count : DASH}
          </td>
        )}
        <td className="hidden pr-1 md:table-cell">{actions}</td>
      </tr>
      {isOpen && (
        <tr id={detailsId} data-search-row="" className={detailClass}>
          <td colSpan={columnCount} className="border-b border-border p-0">{details}</td>
        </tr>
      )}
    </>
  );
}

/** A row expands in place without changing the widths of the party columns. */
export function TransactionResultsList(props: TransactionResultsListProps) {
  const { results, selectedResults, sortBy, sortDirection, onSort, showMatches } = props;
  const [expanded, setExpanded] = useState<Set<string>>(() => new Set(props.initialExpanded));
  const onPhone = useIsMobile();
  const showCounsel = results.some((result) => result.target_counsel !== undefined);
  const allSelected = results.length > 0 && results.every((r) => selectedResults.has(r.agreement_uuid));
  const someSelected = !allSelected && results.some((r) => selectedResults.has(r.agreement_uuid));
  const header = useRef<HTMLTableRowElement>(null);
  const [columnCount, setColumnCount] = useState(1);
  const hasDetails = expanded.size > 0;

  // Spanning hidden cells creates extra columns in a fixed table and collapses
  // the target names. Follow both viewport and container breakpoints in CSS.
  useLayoutEffect(() => {
    if (onPhone || !hasDetails || !header.current) return;
    const cells = Array.from(header.current.cells);
    const measure = () => setColumnCount(
      cells.filter((cell) => getComputedStyle(cell).display !== "none").length,
    );
    measure();
    if (typeof ResizeObserver === "undefined") return;
    const observer = new ResizeObserver(measure);
    cells.forEach((cell) => observer.observe(cell));
    return () => observer.disconnect();
  }, [onPhone, hasDetails, showCounsel, showMatches]);

  const toggle = (id: string) =>
    setExpanded((prev) => {
      const next = new Set(prev);
      if (next.has(id)) next.delete(id);
      else next.add(id);
      return next;
    });

  const selectAll = (
    <Checkbox
      checked={allSelected ? true : someSelected ? "indeterminate" : false}
      onCheckedChange={props.onToggleSelectAll}
      aria-label="Select all deals on this page"
      className="block"
    />
  );
  const rows = results.map((result, index) => (
    <DealRow
      key={result.agreement_uuid}
      result={result}
      props={props}
      isOpen={expanded.has(result.agreement_uuid)}
      onToggle={() => toggle(result.agreement_uuid)}
      onPhone={onPhone}
      newYear={sortBy === "year" && index > 0 && results[index - 1].year !== result.year}
      columnCount={columnCount}
      showCounsel={showCounsel}
    />
  ));

  if (onPhone) {
    return (
      <div className="-mx-2">
        <label className="flex min-h-11 w-fit items-center gap-4 pl-4.5 text-xs text-muted-foreground">
          {selectAll} Select all deals on this page
        </label>
        <ul aria-label="Deals" className="border-t border-border">{rows}</ul>
      </div>
    );
  }

  return (
    <div className="@container -mx-2">
      <table className="w-full table-fixed border-separate border-spacing-0 text-sm tabular-nums">
        <caption className="sr-only">
          Deals. Sort by year, target, acquirer, or value. Expand a row to see deal details.
        </caption>
        <thead className="text-xs text-muted-foreground">
          <tr ref={header} className="deal-head">
            <th scope="col" className="w-8 py-2 pl-2 pr-1">{selectAll}</th>
            <th scope="col" className="w-8 px-0">
              <span className="sr-only">Details</span>
            </th>
            <SortHeader field="year" label="Year" {...{ sortBy, sortDirection, onSort }} className="hidden w-16 px-1 sm:table-cell" />
            <SortHeader field="target" label="Target" {...{ sortBy, sortDirection, onSort }} />
            <SortHeader
              field="acquirer"
              label="Acquirer"
              {...{ sortBy, sortDirection, onSort }}
              className="hidden md:table-cell"
            />
            <SortHeader
              field="value"
              label="Value"
              {...{ sortBy, sortDirection, onSort }}
              className="w-22 text-right"
            />
            <th scope="col" className="hidden w-28 px-2 py-2 text-left font-medium deal-wide">
              Consideration
            </th>
            <th scope="col" className="hidden w-24 px-2 py-2 text-left font-medium deal-status">
              Status
            </th>
            {showCounsel && (
              <th scope="col" className="hidden px-2 py-2 text-left font-medium deal-wide">
                Target counsel
              </th>
            )}
            {showMatches && (
              <th scope="col" className="hidden w-18 px-2 py-2 text-right font-medium sm:table-cell">
                Matches
              </th>
            )}
            <th scope="col" className="hidden w-26 pr-1 md:table-cell deal-actions">
              <span className="sr-only">Actions</span>
            </th>
          </tr>
        </thead>
        <tbody>{rows}</tbody>
      </table>
    </div>
  );
}
