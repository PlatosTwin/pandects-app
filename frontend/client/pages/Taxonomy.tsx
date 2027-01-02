import { useEffect, useMemo, useRef, useState } from "react";
import { useResetDraftOnOwnerChange } from "@/hooks/use-draft-owner";
import { Link, useSearchParams } from "react-router-dom";
import { ChevronRight, ListTree, Search, X } from "lucide-react";

import { PageShell } from "@/components/PageShell";
import { EmptyState, ErrorState } from "@/components/StateMessage";
import { TaxonomyExportButtons } from "@/components/taxonomy/TaxonomyExportButtons";
import { TaxonomyNodePanel } from "@/components/taxonomy/TaxonomyNodePanel";
import { wrapTaxonomyId } from "@/components/taxonomy/wrap-id";
import { formatNumber } from "@/lib/format-utils";
import {
  countNoun,
  taxonomySearchHref,
} from "@/components/taxonomy/taxonomy-nodes";
import { Accordion, AccordionContent, AccordionItem } from "@/components/ui/accordion";
import { Badge } from "@/components/ui/badge";
import { CopyButton } from "@/components/ui/copy-button";
import { Eyebrow } from "@/components/ui/eyebrow";
import { ExternalLink } from "@/components/ui/external-link";
import { Input } from "@/components/ui/input";
import { Label } from "@/components/ui/label";
import { SegmentedControl } from "@/components/ui/segmented-control";
import { Sheet, SheetContent, SheetTitle } from "@/components/ui/sheet";
import { Skeleton } from "@/components/ui/skeleton";
import { textLinkClass } from "@/components/ui/text-link";
import { useHydrated } from "@/hooks/use-hydrated";
import { useMediaQuery } from "@/hooks/use-media-query";
import { useIsMobile } from "@/hooks/use-mobile";
import { useTaxonomy, useTaxonomyCounts } from "@/hooks/use-taxonomy";
import { scheduleWhenBrowserIdle } from "@/lib/idle";
import { UNLABELED_GROUP_IDS } from "@/lib/clause-type-index";
import { getDocsUrl } from "@/lib/docs-url";
import type { TaxonomyKind } from "@/lib/query-keys";
import {
  buildTaxonomyEntries,
  buildTaxonomySearchEntries,
  filterTaxonomySearchEntries,
  normalizeForTaxonomySearch,
  taxonomyPattern,
  groupTaxonomyResults,
  isTaxonomyType,
} from "@/lib/taxonomy-search";
import { countOf, formatTaxonomyTreeText, taxonomyTextFileName } from "@/lib/taxonomy-export";
import { restoreFocus } from "@/lib/restore-focus";
import { cn } from "@/lib/utils";
import { highlightTaxonomyLabel } from "./taxonomy/highlight";
import { TileAccordionHeader } from "./taxonomy/TileAccordionHeader";

type TaxonomyViewMode = "tile" | "tree";

const TAB_OPTIONS = [
  { value: "main", label: "Main" },
  { value: "tax", label: "Tax" },
] as const;

const VIEW_OPTIONS = [
  { value: "tree", label: "Tree" },
  { value: "tile", label: "Tile" },
] as const;

/** The detail panel docks beside the tree at `lg`; below it, it opens as a sheet. */
const DOCKED_PANEL_QUERY = "(min-width: 1024px)";

function useDockedPanel(): boolean {
  // Prerendered HTML has the docked panel; phones switch to the sheet after
  // hydration instead of mismatching on the first render.
  return useMediaQuery(DOCKED_PANEL_QUERY, true);
}

/**
 * The list of clause types that the build put in this page (prerender/components.tsx).
 * It is read from the page so that the taxonomy is not part of any script.
 */
const servedOutline = typeof document === "undefined"
  ? undefined
  : document.getElementById("taxonomy-outline")?.innerHTML;

export default function Taxonomy() {
  return <TaxonomyPage outline={servedOutline} />;
}

export function TaxonomyPage({ outline }: { outline?: string }) {
  const docsUrl = getDocsUrl();
  const [searchParams, setSearchParams] = useSearchParams();
  // The prerendered HTML is the bare page's: hydrate without the URL's tab and
  // node, and fetch nothing until they are known.
  const hydrated = useHydrated();
  const currentTab: TaxonomyKind =
    hydrated && searchParams.get("tab") === "tax" ? "tax" : "main";
  const selectedId = hydrated ? searchParams.get("node")?.trim().toLowerCase() : null;
  const {
    taxonomyTree,
    isLoading: isTreeLoading,
    error,
    rawError,
    retry,
  } = useTaxonomy({ kind: currentTab, enabled: hydrated });
  const isLoading = !hydrated || isTreeLoading;
  const { counts, isLoading: isCountsLoading } = useTaxonomyCounts({ kind: currentTab, enabled: hydrated });
  const [searchQuery, setSearchQuery] = useState("");
  const isMobile = useIsMobile();
  const isPanelDocked = useDockedPanel();
  const [hasActivatedSearch, setHasActivatedSearch] = useState(false);
  const [openLevel1, setOpenLevel1] = useState<string[]>([]);
  const [openLevel2ByParent, setOpenLevel2ByParent] = useState<Record<string, string[]>>(
    {},
  );
  const [viewMode, setViewMode] = useState<TaxonomyViewMode>("tree");
  const [shouldRenderTree, setShouldRenderTree] = useState(false);
  const [showIds, setShowIds] = useState(false);
  const [foldedFamilies, setFoldedFamilies] = useState<ReadonlySet<string>>(new Set());
  useResetDraftOnOwnerChange(() => {
    setSearchQuery("");
    setHasActivatedSearch(false);
    setFoldedFamilies(new Set());
  });
  const searchField = useRef<HTMLInputElement>(null);
  const setQuery = (value: string) => {
    setHasActivatedSearch(true);
    setSearchQuery(value);
    setFoldedFamilies(new Set());
  };
  const sheetBody = useRef<HTMLDivElement>(null);
  const lastEntry = useRef<string | null>(null);
  useEffect(() => {
    if (selectedId) lastEntry.current = selectedId;
    // Following a parent or child replaces the focused link with a new node.
    if (!selectedId || !sheetBody.current) return;
    sheetBody.current.scrollTop = 0;
    sheetBody.current.focus({ preventScroll: true });
  }, [selectedId]);

  const endpointPath = currentTab === "tax" ? "/v1/taxonomy/tax-clauses" : "/v1/taxonomy";
  const endpointDocsUrl =
    currentTab === "tax"
      ? `${docsUrl}/docs/pandects/get-tax-clause-taxonomy`
      : `${docsUrl}/docs/pandects/get-taxonomy`;
  const treeTitle = currentTab === "tax" ? "Tax clause types" : "Clause types";
  const taxonomySearchLabel =
    currentTab === "tax" ? "Find a clause class" : "Find a section class";
  const taxonomySearchPlaceholder = currentTab === "tax" ? "Clause type or ID" : "Section type or ID";
  const emptySearchMessage =
    currentTab === "tax" ? "No matching tax clause types yet." : "No matching section types yet.";
  const taxonomyEntries = useMemo(
    () => (taxonomyTree ? buildTaxonomyEntries(taxonomyTree) : []),
    [taxonomyTree],
  );
  const flattenedEntries = useMemo(
    () =>
      hasActivatedSearch && taxonomyEntries.length > 0
        ? buildTaxonomySearchEntries(taxonomyEntries)
        : [],
    [hasActivatedSearch, taxonomyEntries],
  );
  const normalizedQueryValue = normalizeForTaxonomySearch(searchQuery);
  const hasQuery = normalizedQueryValue.length > 0;
  const queryPattern = useMemo(() => taxonomyPattern(searchQuery), [searchQuery]);
  const searchResults = useMemo(() => {
    if (!hasQuery || flattenedEntries.length === 0) {
      return [];
    }
    return filterTaxonomySearchEntries(flattenedEntries, searchQuery);
  }, [flattenedEntries, hasQuery, searchQuery]);
  const visibleEntries = useMemo(
    () => hasQuery ? groupTaxonomyResults(taxonomyEntries, searchResults) : taxonomyEntries,
    [hasQuery, taxonomyEntries, searchResults],
  );
  const resultById = useMemo(
    () => new Map(searchResults.map((result) => [result.id, result])),
    [searchResults],
  );
  const groupIds = useMemo(
    () => new Set(taxonomyEntries.flatMap((entry) =>
      entry.children.filter((child) => !isTaxonomyType(child)).map((child) => child.id),
    )),
    [taxonomyEntries],
  );

  // The tree waits for data; a search shows it at once, otherwise it mounts
  // when the browser is idle (below).
  const treeDataReady = !isLoading && taxonomyEntries.length > 0;
  if (!treeDataReady && shouldRenderTree) setShouldRenderTree(false);
  if (treeDataReady && hasQuery && !shouldRenderTree) setShouldRenderTree(true);

  useEffect(() => {
    if (isLoading || taxonomyEntries.length === 0 || hasQuery) return;
    const cancelDeferredTree = scheduleWhenBrowserIdle(() => {
      setShouldRenderTree(true);
    }, 1800);
    return cancelDeferredTree;
  }, [hasQuery, isLoading, taxonomyEntries.length]);

  const renderHighlighted = (label: string) =>
    highlightTaxonomyLabel(label, queryPattern);

  const updateParams = (mutate: (params: URLSearchParams) => void) => {
    const nextParams = new URLSearchParams(searchParams);
    mutate(nextParams);
    setSearchParams(nextParams, { replace: true });
  };

  const selectNode = (standardId: string | null) => {
    updateParams((params) => {
      if (standardId) params.set("node", standardId);
      else params.delete("node");
    });
  };

  const resultLabel = (id: string) => {
    const match = resultById.get(id);
    return match
      ? `View clause: ${[match.l1, match.l2, match.l3].filter(Boolean).join(" > ")}`
      : undefined;
  };
  const toggleFamily = (id: string) => {
    const next = new Set(foldedFamilies);
    if (next.has(id)) next.delete(id);
    else next.add(id);
    setFoldedFamilies(next);
  };
  const renderId = (id: string) =>
    highlightTaxonomyLabel(id, queryPattern, wrapTaxonomyId);
  const idMatches = (id: string) =>
    queryPattern?.test(resultById.get(id)?.idNormalized ?? "");
  const activeRule = "relative before:absolute before:inset-y-2 before:left-0 before:w-0.5 before:bg-vermilion";

  const totals = useMemo(() => {
    const groups = taxonomyEntries.reduce((sum, entry) => sum + entry.groupCount, 0);
    const types = taxonomyEntries.reduce((sum, entry) => sum + entry.typeCount, 0);
    return { categories: taxonomyEntries.length, groups, types };
  }, [taxonomyEntries]);

  const handleTabChange = (nextTab: TaxonomyKind) => {
    updateParams((params) => {
      if (nextTab === "main") params.delete("tab");
      else params.set("tab", nextTab);
      params.delete("node");
    });
    setSearchQuery("");
    setHasActivatedSearch(false);
    setOpenLevel1([]);
    setOpenLevel2ByParent({});
    setFoldedFamilies(new Set());
  };

  const nodeCount = (id: string) =>
    counts ? (
      <span
        className={cn("shrink-0 text-right text-xs tabular-nums md:w-14 md:text-[13px]", id === selectedId ? "font-medium text-primary" : "text-muted-foreground")}
        aria-label={`${formatNumber(counts[id] ?? 0)} ${countNoun(currentTab, counts[id] ?? 0)}`}
      >
        {formatNumber(counts[id] ?? 0)}
      </span>
    ) : isCountsLoading ? (
      <Skeleton className="h-3 w-8 shrink-0" aria-hidden="true" />
    ) : null;

  const searchLink = (id: string, label: string, className?: string) => (
    <Link
      to={taxonomySearchHref(currentTab, id)}
      aria-label={`Find ${label} in search`}
      title="Find in search"
      className={cn(
        "inline-flex size-11 shrink-0 items-center justify-center rounded-lg md:size-8 text-muted-foreground transition-colors hover:bg-accent/60 hover:text-foreground focus-visible:outline-hidden focus-visible:ring-2 focus-visible:ring-ring",
        className,
      )}
    >
      <Search className="h-4 w-4" aria-hidden="true" />
    </Link>
  );

  const treeRow = (
    id: string,
    label: string,
    level: 1 | 2 | 3,
    isType: boolean,
    canFold = false,
  ) => {
    const isSelected = selectedId === id;
    const folded = foldedFamilies.has(id);
    const includeId = (!isMobile && showIds) || idMatches(id);
    return (
      <div
        id={`taxonomy-l${level}-${id}`}
        className={cn(
          "flex items-center gap-1 rounded-sm pl-2 hover:bg-muted/60 md:gap-2",
          isSelected && activeRule,
        )}
      >
        {canFold ? (
          <button
            type="button"
            className="-ml-2 inline-flex size-11 shrink-0 items-center justify-center rounded-sm hover:bg-accent md:size-7"
            onClick={() => toggleFamily(id)}
            aria-expanded={!folded}
            aria-label={`${folded ? "Expand" : "Collapse"} ${label}`}
          >
            <ChevronRight className={cn("size-4", !folded && "rotate-90")} aria-hidden="true" />
          </button>
        ) : null}
        <button
          type="button"
          onClick={() => selectNode(id)}
          aria-label={resultLabel(id)}
          aria-pressed={isSelected}
          data-taxonomy-entry={id}
          className={cn(
            "grid min-h-11 min-w-0 flex-1 content-center items-baseline gap-x-3 rounded-sm py-1.5 text-left focus-visible:outline-hidden focus-visible:ring-2 focus-visible:ring-ring md:min-h-9",
            includeId && "@min-[40rem]:grid-cols-[minmax(0,1fr)_15rem]",
          )}
        >
          <span
            className={cn(
              "wrap-anywhere text-sm",
              level === 1 && "text-base font-semibold tracking-tight md:text-lg",
              level === 2 && !isType && "font-medium text-muted-foreground",
              isSelected && "font-semibold text-primary",
            )}
          >
            {renderHighlighted(label)}
          </span>
          {includeId ? (
            <span className="wrap-anywhere font-mono text-[11px] text-muted-foreground">{renderId(id)}</span>
          ) : null}
        </button>
        {nodeCount(id)}
        {isType ? searchLink(id, label) : <span className="w-11 shrink-0 md:w-8" aria-hidden="true" />}
      </div>
    );
  };

  const inspectMatch = (id: string) => (
    <button
      type="button"
      className="pointer-events-auto rounded-sm px-1 py-2 text-sm font-medium text-primary hover:underline"
      onClick={() => selectNode(id)}
      aria-pressed={selectedId === id}
      aria-label={resultLabel(id)}
      data-taxonomy-entry={id}
    >
      View
    </button>
  );

  /** One type in the tile view. */
  const tileType = (id: string, label: string, domId: string) => {
    const isSelected = selectedId === id;
    return (
      <div
        id={domId}
        className={cn(
          "flex h-full items-start gap-1 rounded-md border p-1 motion-safe:transition-colors",
          "border-border bg-background",
          isSelected && activeRule,
        )}
      >
        <button
          type="button"
          onClick={() => selectNode(id)}
          aria-pressed={isSelected}
          aria-label={resultLabel(id)}
          data-taxonomy-entry={id}
          className="min-w-0 flex-1 rounded-md px-2 py-1.5 text-left hover:bg-accent/60 focus-visible:outline-hidden focus-visible:ring-2 focus-visible:ring-ring"
        >
          <span className={cn("block wrap-anywhere text-sm font-medium", isSelected && "font-semibold text-primary")}>{renderHighlighted(label)}</span>
          <span className="mt-0.5 flex flex-wrap items-baseline gap-x-2 text-xs text-muted-foreground">
            {!isMobile || idMatches(id) ? <span className="w-full wrap-anywhere text-balance font-mono">{renderId(id)}</span> : null}
            {counts ? (
              <span className="tabular-nums">
                {formatNumber(counts[id] ?? 0)} {countNoun(currentTab, counts[id] ?? 0)}
              </span>
            ) : null}
          </span>
        </button>
        {UNLABELED_GROUP_IDS.has(id) ? null : searchLink(id, label)}
      </div>
    );
  };

  const panel = selectedId ? (
    <TaxonomyNodePanel
      key={`${currentTab}:${selectedId}`}
      kind={currentTab}
      standardId={selectedId}
      onSelectNode={selectNode}
      titleId="taxonomy-node-title"
    />
  ) : null;

  return (
    <PageShell
      layout="data"
      title="Taxonomy"
      description={
        <>
          Browse {currentTab === "tax" ? "tax" : "M&A"} clause families and their standard IDs. Counts cover only labeled agreements.{" "}
          <ExternalLink href={endpointDocsUrl} className={textLinkClass} title={endpointPath}>
            Taxonomy API
          </ExternalLink>
        </>
      }
      actions={
        <SegmentedControl
          aria-label="Taxonomy mode"
          value={currentTab}
          onValueChange={handleTabChange}
          options={TAB_OPTIONS}
        />
      }
    >
      <div className="lg:grid lg:grid-cols-[minmax(0,1fr)_320px] lg:gap-6 xl:grid-cols-[minmax(0,1fr)_360px] xl:gap-8">
        <div className="grid min-w-0 grid-cols-1 content-start gap-4">
          <section aria-labelledby="taxonomy-controls" role="search">
            <Label id="taxonomy-controls" htmlFor="taxonomy-search-input" className="sr-only">
              {taxonomySearchLabel}
            </Label>
            <div className="relative">
              <Search
                className="pointer-events-none absolute left-3 top-1/2 h-4 w-4 -translate-y-1/2 text-muted-foreground"
                aria-hidden="true"
              />
              <Input
                ref={searchField}
                id="taxonomy-search-input"
                disabled={!hydrated}
                value={searchQuery}
                onChange={(event) => setQuery(event.target.value)}
                onFocus={() => setHasActivatedSearch(true)}
                placeholder={taxonomySearchPlaceholder}
                className="h-11 pl-10 pr-11 text-base md:text-sm"
                autoComplete="off"
              />
              {searchQuery ? (
                <button
                  type="button"
                  aria-label="Clear taxonomy search"
                  className="absolute top-0 right-0 inline-flex size-11 items-center justify-center rounded-md text-muted-foreground hover:text-foreground"
                  onClick={() => {
                    setQuery("");
                    searchField.current?.focus();
                  }}
                >
                  <X className="size-4" aria-hidden="true" />
                </button>
              ) : null}
            </div>
          </section>

          <section aria-labelledby="taxonomy-tree">
            <div className="flex flex-wrap items-center justify-between gap-2">
              <div>
                <h2 id="taxonomy-tree" className="text-base font-semibold">{treeTitle}</h2>
                {!isLoading && taxonomyEntries.length > 0 ? (
                  <p className="text-xs tabular-nums text-muted-foreground" role="status">
                    {hasQuery ? (
                      <span className="font-medium text-vermilion">
                        {searchResults.length} {searchResults.length === 1 ? "match" : "matches"}
                      </span>
                    ) : (
                      <>{countOf(totals.categories, "category", "categories")} · {countOf(totals.groups, "group")} · {countOf(totals.types, "type")}</>
                    )}
                  </p>
                ) : null}
              </div>
              <div className="flex flex-wrap items-center gap-2 sm:justify-end">
                {viewMode === "tree" && !isMobile ? (
                  <label className="flex cursor-pointer items-center gap-1.5 text-xs text-muted-foreground">
                    <input type="checkbox" checked={showIds} onChange={() => setShowIds(!showIds)} className="size-3.5 accent-primary" />
                    Show IDs
                  </label>
                ) : null}
                <TaxonomyExportButtons
                  // Remount on tab change so a "Copied" flash from the previous
                  // taxonomy can't linger over the one now loading, matching how
                  // handleTabChange clears the page's other transient state.
                  key={currentTab}
                  getText={() => formatTaxonomyTreeText(taxonomyEntries)}
                  fileName={taxonomyTextFileName(currentTab)}
                  disabled={isLoading || taxonomyEntries.length === 0}
                />
                <SegmentedControl<TaxonomyViewMode>
                  aria-label="Taxonomy view"
                  size="sm"
                  value={viewMode}
                  onValueChange={setViewMode}
                  options={VIEW_OPTIONS}
                />
              </div>
            </div>

            <div className="mt-3" aria-busy={isLoading}>
              {error ? (
                <ErrorState variant="card" error={rawError} onRetry={retry} />
              ) : (isLoading || (taxonomyEntries.length > 0 && !shouldRenderTree)) && outline && currentTab === "main" ? (
                <div className="min-h-112">
                  <div
                    id="taxonomy-outline"
                    className="max-h-96 overflow-y-auto text-sm"
                    suppressHydrationWarning
                    dangerouslySetInnerHTML={{ __html: outline }}
                  />
                </div>
              ) : isLoading || (taxonomyEntries.length > 0 && !shouldRenderTree) ? (
                <div className="min-h-112 space-y-4" role="status" aria-live="polite">
                  <Skeleton className="h-32 w-full" />
                  <Skeleton className="h-32 w-full" />
                  <Skeleton className="h-32 w-full" />
                </div>
              ) : taxonomyEntries.length === 0 ? (
                <EmptyState
                  variant="card"
                  icon={ListTree}
                  title="No taxonomy entries are available right now."
                />
              ) : !visibleEntries.length ? (
                <p className="border-t border-border py-5 text-sm">{emptySearchMessage}</p>
              ) : viewMode === "tile" ? (
                <Accordion
                  type="multiple"
                  key={normalizedQueryValue}
                  defaultValue={hasQuery ? visibleEntries.map((entry) => entry.id) : openLevel1}
                  onValueChange={hasQuery ? undefined : setOpenLevel1}
                  className="border-t border-border"
                >
                  {visibleEntries.map((entry) => entry.children.length === 0 ? (
                    <div key={entry.id}>{tileType(entry.id, entry.label, `taxonomy-l1-${entry.id}`)}</div>
                  ) : (
                    <AccordionItem
                      key={entry.id}
                      value={entry.id}
                      id={`taxonomy-l1-${entry.id}`}
                      className={cn("border-border", selectedId === entry.id && "border-l-2 border-l-vermilion")}
                    >
                      <TileAccordionHeader
                        headingLevel="h3"
                        titleId={`taxonomy-l1-${entry.id}-title`}
                        ariaLabel={`Toggle ${entry.label}`}
                        className="px-2 py-4"
                      >
                        <div className="flex w-full flex-wrap items-center justify-between gap-2">
                          <div className="flex flex-wrap items-center gap-x-3 gap-y-1">
                            <span id={`taxonomy-l1-${entry.id}-title`} className="wrap-anywhere text-lg font-semibold tracking-tight text-foreground">
                              {renderHighlighted(entry.label)}
                            </span>
                            {!isMobile || idMatches(entry.id) ? (
                              <span className="inline-flex min-w-0 items-center gap-1">
                                <span className="wrap-anywhere text-balance font-mono text-[13px] text-muted-foreground">
                                  {renderId(entry.id)}
                                </span>
                                <CopyButton
                                  value={entry.id}
                                  label="Copy level 1 ID"
                                  className="pointer-events-auto"
                                />
                              </span>
                            ) : null}
                          </div>
                          {hasQuery ? (resultById.has(entry.id) ? inspectMatch(entry.id) : null) : (
                            <div className="flex items-center gap-2">
                              {entry.groupCount > 0 ? (
                                <Badge variant="count">{countOf(entry.groupCount, "Group")}</Badge>
                              ) : null}
                              <Badge variant="count">{countOf(entry.typeCount, "Type")}</Badge>
                            </div>
                          )}
                        </div>
                      </TileAccordionHeader>
                      <AccordionContent className="pb-4 pt-0">
                        <Accordion
                          type="multiple"
                          defaultValue={hasQuery ? entry.children.map((child) => child.id) : openLevel2ByParent[entry.id] ?? []}
                          onValueChange={hasQuery ? undefined : (value) => {
                            setOpenLevel2ByParent((prev) => ({ ...prev, [entry.id]: value }));
                          }}
                          className="space-y-2"
                        >
                          {entry.children.map((child) =>
                            child.children.length === 0 ? (
                              <div key={child.id}>
                                {tileType(child.id, child.label, `taxonomy-l2-${child.id}`)}
                              </div>
                            ) : (
                              <AccordionItem
                                key={child.id}
                                value={child.id}
                                id={`taxonomy-l2-${child.id}`}
                                className={cn("border-border bg-muted/50", selectedId === child.id && "border-l-2 border-l-vermilion")}
                              >
                                <TileAccordionHeader
                                  headingLevel="h4"
                                  titleId={`taxonomy-l2-${child.id}-title`}
                                  ariaLabel={`Toggle ${child.label}`}
                                  className="px-4 py-3"
                                >
                                  <div className="flex w-full flex-wrap items-center justify-between gap-2">
                                    <div className="flex flex-wrap items-center gap-x-3 gap-y-1">
                                      <span id={`taxonomy-l2-${child.id}-title`} className="wrap-anywhere text-sm font-semibold text-foreground">
                                        {renderHighlighted(child.label)}
                                      </span>
                                      {!isMobile || idMatches(child.id) ? (
                                        <span className="inline-flex min-w-0 items-center gap-1">
                                          <span className="wrap-anywhere text-balance font-mono text-[11px] text-muted-foreground">
                                            {renderId(child.id)}
                                          </span>
                                          <CopyButton
                                            value={child.id}
                                            label="Copy level 2 ID"
                                            className="pointer-events-auto"
                                          />
                                        </span>
                                      ) : null}
                                    </div>
                                    {hasQuery ? (resultById.has(child.id) ? inspectMatch(child.id) : null) : (
                                      <Badge variant="count">{countOf(child.children.length, "Type")}</Badge>
                                    )}
                                  </div>
                                </TileAccordionHeader>
                                <AccordionContent className="px-4 pb-4 pt-0">
                                  <ul className="grid grid-cols-1 gap-2 sm:grid-cols-2 min-[1360px]:grid-cols-3">
                                    {child.children.map((leaf) => (
                                      <li key={leaf.id}>
                                        {tileType(leaf.id, leaf.label, `taxonomy-l3-${leaf.id}`)}
                                      </li>
                                    ))}
                                  </ul>
                                </AccordionContent>
                              </AccordionItem>
                            ),
                          )}
                        </Accordion>
                      </AccordionContent>
                    </AccordionItem>
                  ))}
                </Accordion>
              ) : (
                <div className="border-y border-border py-3">
                  {counts || isCountsLoading ? (
                    <div className="flex justify-end pb-1 pr-10" aria-hidden="true">
                      <Eyebrow>{currentTab === "tax" ? "Clauses" : "Sections"}</Eyebrow>
                    </div>
                  ) : null}
                  <ul className="@container divide-y divide-border">
                    {visibleEntries.map((entry) => (
                      <li key={entry.id} className="py-3 first:pt-0">
                        {treeRow(entry.id, entry.label, 1, false, entry.children.length > 0)}
                        {entry.children.length && !foldedFamilies.has(entry.id) ? (
                          <ul className="ml-3 md:ml-5">
                            {entry.children.map((child) => (
                              <li key={child.id}>
                                {treeRow(child.id, child.label, 2, !groupIds.has(child.id))}
                                {child.children.length > 0 ? (
                                  <ul className="ml-3 md:ml-5">
                                    {child.children.map((leaf) => (
                                      <li key={leaf.id}>{treeRow(leaf.id, leaf.label, 3, true)}</li>
                                    ))}
                                  </ul>
                                ) : null}
                              </li>
                            ))}
                          </ul>
                        ) : null}
                      </li>
                    ))}
                  </ul>
                </div>
              )}
            </div>
          </section>
        </div>

        {isPanelDocked ? (
          <aside aria-labelledby={panel ? "taxonomy-node-title" : undefined} className="hidden min-w-0 lg:block">
            <div className="sticky top-24 max-h-[calc(100vh-7rem)] surface-mist overflow-y-auto p-5">
              {panel ?? (
                <EmptyState
                  variant="inline"
                  icon={ListTree}
                  title="Select an entry"
                  body="Its path, count, and an example appear here."
                />
              )}
            </div>
          </aside>
        ) : null}
      </div>

      {!isPanelDocked ? (
        <Sheet
          open={Boolean(selectedId)}
          onOpenChange={(open) => {
            if (!open) selectNode(null);
          }}
        >
          <SheetContent
            side="bottom"
            className="flex max-h-[85dvh] flex-col gap-0 overflow-hidden rounded-t-2xl p-0"
            aria-describedby={undefined}
            // The address opens the sheet, so it can have no opener, and a link
            // in the sheet can show another entry than the one that opened it.
            onCloseAutoFocus={(event) => {
              const entry = Array.from(document.querySelectorAll<HTMLElement>("[data-taxonomy-entry]"))
                .find((button) => button.dataset.taxonomyEntry === lastEntry.current);
              if (entry) {
                event.preventDefault();
                entry.focus({ preventScroll: true });
              } else {
                restoreFocus(() => document.getElementById("main-content"));
              }
            }}
          >
            <SheetTitle className="shrink-0 border-b px-5 py-4 pr-14 text-base">Taxonomy</SheetTitle>
            <div
              ref={sheetBody}
              role="region"
              aria-labelledby="taxonomy-node-title"
              tabIndex={-1}
              className="overflow-y-auto overscroll-contain p-5 pb-[max(1.25rem,env(safe-area-inset-bottom))] focus-visible:-outline-offset-2"
            >
              {panel}
            </div>
          </SheetContent>
        </Sheet>
      ) : null}
    </PageShell>
  );
}
