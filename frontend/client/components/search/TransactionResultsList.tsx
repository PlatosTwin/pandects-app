import { Fragment, useLayoutEffect, useRef, useState, type MouseEvent, type ReactNode } from "react";
import { Link } from "react-router-dom";
import { ArrowDown, ArrowRight, ArrowUp, ArrowUpDown, ChevronRight } from "lucide-react";
import { Badge } from "@/components/ui/badge";
import { Button } from "@/components/ui/button";
import { Checkbox } from "@/components/ui/checkbox";
import { ExternalLink } from "@/components/ui/external-link";
import { FlagAsInaccurateButton } from "@/components/FlagAsInaccurateButton";
import { StarButton } from "@/components/StarButton";
import type { ResultsDensity } from "@/components/search/ResultsToolbar";
import type { SortField } from "@shared/search";
import { formatCompactCurrencyValue, formatDateValue, formatEnumValue } from "@/lib/format-utils";
import { useMediaQuery } from "@/hooks/use-media-query";
import { formatIndustry } from "@/lib/naics";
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
      className={cn("px-2 py-2 text-left font-medium", className)}
    >
      <button
        type="button"
        onClick={() => onSort(field)}
        className={cn(
          "inline-flex items-center gap-1 rounded px-1 py-0.5 hover:text-foreground focus-visible:outline-hidden focus-visible:ring-2 focus-visible:ring-ring",
          field === "value" ? "-mr-1" : "-ml-1",
          active && "text-foreground",
        )}
      >
        {label}
        <Icon className={cn("h-3.5 w-3.5", !active && "opacity-50")} aria-hidden="true" />
      </button>
      {field === "value" && <span className="sm:hidden"> / Year</span>}
    </th>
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
}: {
  result: TransactionSearchResult;
  props: TransactionResultsListProps;
}) {
  const pattern = (terms?: string[]) => literalTermsPattern(terms) ?? props.highlightPattern ?? null;
  const showPanel = props.showMatches;
  const onPhone = useMediaQuery("(max-width: 639px)");
  const actions = (
    <div className="flex flex-wrap items-center gap-x-4 gap-y-2 border-border/60 sm:border-t sm:pt-3">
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
        <p className="hidden text-sm text-muted-foreground sm:block">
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
          showPanel && "lg:grid-cols-[minmax(0,1fr)_minmax(0,1.25fr)]",
        )}
      >
        <dl className="grid grid-cols-2 gap-x-6 gap-y-3 self-start sm:grid-cols-[repeat(auto-fill,minmax(9.5rem,1fr))]">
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
          <Fact label="Target PE-backed">{yesNo(result.target_pe)}</Fact>
          <Fact label="Acquirer PE-backed">{yesNo(result.acquirer_pe)}</Fact>
          <Fact label="Cash">{formatCompactCurrencyValue(result.transaction_price_cash)}</Fact>
          <Fact label="Stock">{formatCompactCurrencyValue(result.transaction_price_stock)}</Fact>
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

/**
 * Deals as a dense, sortable table. A row (or its chevron) expands in place
 * to show the deal facts and, with a clause type or keyword, the sections
 * that matched. Also serves as the "browse all deals" view with no filters.
 */
export function TransactionResultsList(props: TransactionResultsListProps) {
  const {
    results,
    selectedResults,
    onToggleResultSelection,
    onToggleSelectAll,
    sortBy,
    sortDirection,
    onSort,
    density = "comfy",
    showMatches,
  } = props;
  const [expanded, setExpanded] = useState<Set<string>>(() => new Set(props.initialExpanded));
  const showCounsel = results.some((result) => result.target_counsel !== undefined);
  const allSelected = results.length > 0 && results.every((r) => selectedResults.has(r.agreement_uuid));
  const someSelected = !allSelected && results.some((r) => selectedResults.has(r.agreement_uuid));
  // Center controls on the first text line. Leave room for Open at md and the larger star at xl.
  const cellY = density === "compact" ? "py-1.5 md:py-2.5 xl:py-3.5" : "py-2.5 md:py-3.5 xl:py-4.5";
  const header = useRef<HTMLTableRowElement>(null);
  const [columnCount, setColumnCount] = useState(1);
  const hasDetails = expanded.size > 0;

  // Spanning hidden cells creates extra columns in a fixed table and collapses
  // the target names. Follow both viewport and container breakpoints in CSS.
  useLayoutEffect(() => {
    if (!hasDetails || !header.current) return;
    const cells = Array.from(header.current.cells);
    const measure = () => setColumnCount(
      cells.filter((cell) => getComputedStyle(cell).display !== "none").length,
    );
    measure();
    if (typeof ResizeObserver === "undefined") return;
    const observer = new ResizeObserver(measure);
    cells.forEach((cell) => observer.observe(cell));
    return () => observer.disconnect();
  }, [hasDetails, showCounsel, showMatches]);

  const toggle = (id: string) =>
    setExpanded((prev) => {
      const next = new Set(prev);
      if (next.has(id)) next.delete(id);
      else next.add(id);
      return next;
    });

  const onRowClick = (event: MouseEvent<HTMLTableRowElement>, id: string) => {
    if ((event.target as HTMLElement).closest(INTERACTIVE)) return;
    if (window.getSelection()?.toString()) return;
    toggle(id);
  };

  return (
    <div className="@container -mx-2 border-b border-border">
      <table className="w-full table-fixed border-collapse text-sm">
        <caption className="sr-only">
          Deals. Sort by year, target, acquirer, or value. Expand a row to see deal details.
        </caption>
        <thead className="border-b border-border text-xs text-muted-foreground">
          <tr ref={header}>
            <th scope="col" className="w-8 py-2 pl-2 pr-1">
              <Checkbox
                checked={allSelected ? true : someSelected ? "indeterminate" : false}
                onCheckedChange={onToggleSelectAll}
                aria-label="Select all deals on this page"
              />
            </th>
            <th scope="col" className="w-7 px-0 sm:w-8">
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
              className="w-24 pl-1 pr-0 text-right whitespace-nowrap sm:w-22 sm:px-2"
            />
            <th scope="col" className="hidden w-28 px-2 py-2 text-left font-medium @min-[64rem]:table-cell">
              Consideration
            </th>
            <th scope="col" className="hidden w-24 px-2 py-2 text-left font-medium lg:table-cell">
              Status
            </th>
            {showCounsel ? (
              <th scope="col" className="hidden px-2 py-2 text-left font-medium xl:table-cell">
                Target counsel
              </th>
            ) : null}
            {showMatches ? (
              <th scope="col" className="hidden w-18 px-2 py-2 text-right font-medium sm:table-cell">
                Matches
              </th>
            ) : null}
            <th scope="col" className="hidden w-20 px-2 py-2 text-right font-medium md:table-cell xl:w-38">
              <span className="sr-only">Actions</span>
            </th>
          </tr>
        </thead>
        <tbody>
          {results.map((result) => {
            const id = result.agreement_uuid;
            const isOpen = expanded.has(id);
            const isSelected = selectedResults.has(id);
            const target = result.target?.trim() || "Unknown target";
            const acquirer = result.acquirer?.trim() || "Unknown acquirer";
            const detailsId = `deal-details-${id}`;
            return (
              <Fragment key={id}>
                {/* Mouse convenience only: the chevron button is the keyboard path. */}
                <tr
                  onClick={(event) => onRowClick(event, id)}
                  className={cn(
                    "cursor-pointer border-b border-border align-top transition-colors duration-150 last:border-b-0 hover:bg-accent/40",
                    isSelected && "bg-primary/5",
                    // An open row and its details share a primary rail on the left.
                    isOpen && "bg-muted/30 shadow-[inset_3px_0_0_0_hsl(var(--primary))]",
                  )}
                >
                  <td className={cn("pl-2 pr-1", cellY)}>
                    <Checkbox
                      checked={isSelected}
                      onCheckedChange={() => onToggleResultSelection(id)}
                      aria-label={`Select ${target} acquired by ${acquirer}`}
                      className="mt-0.5 block"
                    />
                  </td>
                  <td className={cn("px-0", cellY)}>
                    <button
                      type="button"
                      onClick={() => toggle(id)}
                      aria-expanded={isOpen}
                      data-expanded-result={isOpen ? id : undefined}
                      aria-controls={detailsId}
                      aria-label={`${isOpen ? "Hide" : "Show"} details for ${target}`}
                      className="-my-1 flex h-7 w-7 items-center justify-center rounded-md text-muted-foreground hover:bg-muted hover:text-foreground focus-visible:outline-hidden focus-visible:ring-2 focus-visible:ring-ring"
                    >
                      <ChevronRight className={cn("h-4 w-4 transition-transform", isOpen && "rotate-90")} aria-hidden="true" />
                    </button>
                  </td>
                  <td className={cn("hidden px-1 tabular-nums text-muted-foreground sm:table-cell", cellY)}>{result.year ?? DASH}</td>
                  <td className={cn("min-w-0 px-2", cellY)}>
                    <div className={cn("wrap-anywhere font-medium text-foreground", !isOpen && "max-sm:line-clamp-2 sm:truncate")} title={target}>
                      {target}
                    </div>
                    <div className={cn("wrap-anywhere text-xs text-muted-foreground md:hidden", !isOpen && "truncate")} title={acquirer}>
                      <span aria-hidden="true">← </span>
                      <span className="sr-only">acquired by </span>
                      {acquirer}
                    </div>
                  </td>
                  <td className={cn("hidden min-w-0 px-2 md:table-cell", cellY)}>
                    <div className={cn("wrap-anywhere text-foreground", !isOpen && "truncate")} title={acquirer}>
                      {acquirer}
                    </div>
                  </td>
                  <td className={cn("pl-1 text-right tabular-nums text-foreground sm:px-2", cellY)}>
                    {result.transaction_price_total != null
                      ? formatCompactCurrencyValue(result.transaction_price_total)
                      : DASH}
                    <div className="text-xs text-muted-foreground sm:hidden">{result.year ?? DASH}</div>
                  </td>
                  <td className={cn("hidden wrap-anywhere px-2 text-muted-foreground @min-[64rem]:table-cell", cellY)}>
                    {formatEnumValue(result.transaction_consideration)}
                  </td>
                  <td className={cn("hidden px-2 lg:table-cell", cellY)}>
                    {result.deal_status ? <Badge variant="muted" className="-my-px max-w-full align-top wrap-anywhere">{formatEnumValue(result.deal_status)}</Badge> : DASH}
                  </td>
                  {showCounsel ? (
                    <td className={cn("hidden min-w-0 px-2 text-muted-foreground xl:table-cell", cellY)}>
                      <div className="truncate" title={result.target_counsel ?? undefined}>
                        {result.target_counsel || DASH}
                      </div>
                    </td>
                  ) : null}
                  {showMatches ? (
                    <td className={cn("hidden px-2 text-right tabular-nums sm:table-cell", cellY)}>
                      {result.match_count > 0 ? result.match_count : DASH}
                    </td>
                  ) : null}
                  <td className={cn("hidden px-2 md:table-cell", cellY)}>
                    <div className="flex h-lh items-center justify-end gap-0.5" data-row-ignore>
                      <span className="hidden items-center gap-0.5 xl:flex">
                        <StarButton
                          itemType="agreement"
                          itemUuid={id}
                          context={{ target: result.target, acquirer: result.acquirer, filing_date: result.filing_date }}
                          className="shrink-0"
                        />
                        <FlagAsInaccurateButton source="search_result" agreement_uuid={id} className="shrink-0" />
                      </span>
                      <Button asChild size="sm" variant="link" className="ml-1 h-8 gap-1 px-1">
                        <Link
                          to={props.getAgreementHref(result, showMatches ? result.matched_sections[0]?.section_uuid : null)}
                          aria-label={`Open agreement: ${target} acquired by ${acquirer}`}
                        >
                          Open
                          <ArrowRight aria-hidden="true" />
                        </Link>
                      </Button>
                    </div>
                  </td>
                </tr>
                {isOpen ? (
                  <tr id={detailsId} className="border-b border-border bg-muted/20 last:border-b-0">
                    <td colSpan={columnCount} className="p-0 shadow-[inset_3px_0_0_0_hsl(var(--primary))]">
                      <div className="flex items-center gap-1 border-b border-border/60 px-3 py-2 xl:hidden">
                        <StarButton
                          itemType="agreement"
                          itemUuid={id}
                          context={{ target: result.target, acquirer: result.acquirer, filing_date: result.filing_date }}
                          className="shrink-0"
                        />
                        <FlagAsInaccurateButton source="search_result" agreement_uuid={id} className="shrink-0" />
                      </div>
                      <DealDetails result={result} props={props} />
                    </td>
                  </tr>
                ) : null}
              </Fragment>
            );
          })}
        </tbody>
      </table>
    </div>
  );
}
