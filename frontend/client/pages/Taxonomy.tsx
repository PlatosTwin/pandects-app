import { useEffect, useMemo, useRef, useState } from "react";
import { Link, useSearchParams } from "react-router-dom";
import { ListTree, Search } from "lucide-react";

import { PageShell } from "@/components/PageShell";
import { EmptyState, ErrorState } from "@/components/StateMessage";
import { TaxonomyExportButtons } from "@/components/taxonomy/TaxonomyExportButtons";
import { TaxonomyNodePanel } from "@/components/taxonomy/TaxonomyNodePanel";
import { wrapTaxonomyId } from "@/components/taxonomy/wrap-id";
import {
  countNoun,
  formatNodeCount,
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
import { useHydrated } from "@/hooks/use-hydrated";
import { useMediaQuery } from "@/hooks/use-media-query";
import { useIsMobile } from "@/hooks/use-mobile";
import { useTaxonomy, useTaxonomyCounts } from "@/hooks/use-taxonomy";
import { scheduleWhenBrowserIdle } from "@/lib/idle";
import { getDocsUrl } from "@/lib/docs-url";
import type { TaxonomyKind } from "@/lib/query-keys";
import {
  buildTaxonomyEntries,
  buildTaxonomySearchEntries,
  filterTaxonomySearchEntries,
  normalizeForTaxonomySearch,
  sortTaxonomyResults,
  type TaxonomySearchEntry,
} from "@/lib/taxonomy-search";
import { formatTaxonomyTreeText, taxonomyTextFileName } from "@/lib/taxonomy-export";
import { cn } from "@/lib/utils";
import { highlightTaxonomyLabel } from "./taxonomy/highlight";
import { getResultLevel, getResultLevelStyles } from "./taxonomy/result-level";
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

export default function Taxonomy() {
  const docsUrl = getDocsUrl();
  const [searchParams, setSearchParams] = useSearchParams();
  // The prerendered HTML is the bare page's: hydrate without the URL's tab and
  // node, and fetch nothing until they are known.
  const hydrated = useHydrated();
  const currentTab: TaxonomyKind =
    hydrated && searchParams.get("tab") === "tax" ? "tax" : "main";
  const selectedId = hydrated ? searchParams.get("node") : null;
  const {
    taxonomyTree,
    isLoading: isTreeLoading,
    error,
    rawError,
    retry,
  } = useTaxonomy({ kind: currentTab, enabled: hydrated });
  const isLoading = !hydrated || isTreeLoading;
  const { counts } = useTaxonomyCounts({ kind: currentTab, enabled: hydrated });
  const [searchQuery, setSearchQuery] = useState("");
  const isMobile = useIsMobile();
  const isPanelDocked = useDockedPanel();
  const [hasActivatedSearch, setHasActivatedSearch] = useState(false);
  const [openLevel1, setOpenLevel1] = useState<string[]>([]);
  const [openLevel2ByParent, setOpenLevel2ByParent] = useState<Record<string, string[]>>(
    {},
  );
  const [viewMode, setViewMode] = useState<TaxonomyViewMode>("tree");
  const [highlightedId, setHighlightedId] = useState<string | null>(null);
  const [shouldRenderTree, setShouldRenderTree] = useState(false);
  const highlightTimerRef = useRef<number | null>(null);
  const sheetBody = useRef<HTMLDivElement>(null);
  useEffect(() => {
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
  const treeTitle = currentTab === "tax" ? "Tax Taxonomy Tree" : "Taxonomy Tree";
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
  const searchResults = useMemo(() => {
    if (!hasQuery || flattenedEntries.length === 0) {
      return [];
    }
    return filterTaxonomySearchEntries(flattenedEntries, searchQuery);
  }, [flattenedEntries, hasQuery, searchQuery]);
  const orderedResults = useMemo(
    () => sortTaxonomyResults(searchResults),
    [searchResults],
  );

  useEffect(() => {
    return () => {
      if (highlightTimerRef.current) {
        window.clearTimeout(highlightTimerRef.current);
      }
    };
  }, []);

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
    highlightTaxonomyLabel(label, normalizedQueryValue);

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

  const addUnique = (items: string[], value: string) =>
    items.includes(value) ? items : [...items, value];

  const handleResultClick = (result: TaxonomySearchEntry) => {
    const level1Id = result.l1Id;
    const level2Id = result.l2Id;
    const level3Id = result.l3Id;
    selectNode(level3Id ?? level2Id ?? level1Id);
    // A sheet covers the tree. Keep the results in place for dismissal.
    if (!isPanelDocked) return;

    setShouldRenderTree(true);
    const targetId = level3Id
      ? `taxonomy-l3-${level3Id}`
      : level2Id
        ? `taxonomy-l2-${level2Id}`
        : `taxonomy-l1-${level1Id}`;

    setOpenLevel1((prev) => addUnique(prev, level1Id));
    if (level2Id) {
      setOpenLevel2ByParent((prev) => ({
        ...prev,
        [level1Id]: addUnique(prev[level1Id] ?? [], level2Id),
      }));
    }

    if (highlightTimerRef.current) {
      window.clearTimeout(highlightTimerRef.current);
    }
    setHighlightedId(targetId);
    highlightTimerRef.current = window.setTimeout(() => {
      setHighlightedId(null);
      highlightTimerRef.current = null;
    }, 2500);

    window.setTimeout(() => {
      const target = document.getElementById(targetId);
      if (target) {
        target.scrollIntoView({ behavior: "smooth", block: "center" });
      }
    }, 25);
  };

  const highlightRingClass = (id: string) =>
    highlightedId === id ? "bg-primary/10 ring-2 ring-primary/35" : "ring-1 ring-transparent";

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
    setHighlightedId(null);
    if (highlightTimerRef.current) {
      window.clearTimeout(highlightTimerRef.current);
      highlightTimerRef.current = null;
    }
  };

  const nodeCount = (id: string) =>
    counts ? (
      <span
        className={cn("shrink-0 text-right text-[13px] tabular-nums md:w-14", id === selectedId ? "font-medium text-primary" : "text-muted-foreground")}
        aria-label={`${formatNodeCount(counts[id] ?? 0)} ${countNoun(currentTab, counts[id] ?? 0)}`}
      >
        {formatNodeCount(counts[id] ?? 0)}
      </span>
    ) : null;

  const searchLink = (id: string, label: string, className?: string) => (
    <Link
      to={taxonomySearchHref(currentTab, id)}
      aria-label={`Find ${label} in search`}
      title="Find in search"
      className={cn(
        "inline-flex h-8 w-8 shrink-0 items-center justify-center rounded-lg text-muted-foreground transition-colors hover:bg-accent/60 hover:text-foreground focus-visible:outline-hidden focus-visible:ring-2 focus-visible:ring-ring",
        className,
      )}
    >
      <Search className="h-4 w-4" aria-hidden="true" />
    </Link>
  );

  /** One selectable row of the tree view. */
  const treeRow = (
    id: string,
    label: string,
    level: 1 | 2 | 3,
    domId: string,
    isType = level === 3,
  ) => {
    const isSelected = selectedId === id;
    return (
      <div
        id={domId}
        className={cn(
          "group flex items-center gap-2 rounded-md pl-2 pr-1 motion-safe:transition-colors",
          isSelected ? "bg-primary/10" : "hover:bg-muted/60",
          highlightRingClass(domId),
        )}
      >
        <button
          type="button"
          onClick={() => selectNode(id)}
          aria-pressed={isSelected}
          className="grid min-h-9 min-w-0 flex-1 content-center items-baseline gap-x-3 rounded-md py-1.5 text-left focus-visible:outline-hidden focus-visible:ring-2 focus-visible:ring-ring @min-[40rem]:grid-cols-[minmax(0,1fr)_15rem]"
        >
          <span
            className={cn(
              "wrap-anywhere",
              isSelected ? "text-primary" : "text-foreground",
              level === 1 ? "text-lg font-semibold tracking-tight" : level === 2 ? "font-medium" : "text-sm",
            )}
          >
            {label}
          </span>
          {!isMobile ? (
            <span className="wrap-anywhere text-balance font-mono text-[11px] text-muted-foreground">{wrapTaxonomyId(id)}</span>
          ) : null}
        </button>
        {nodeCount(id)}
        {isType ? searchLink(id, label) : <span className="w-8 shrink-0" aria-hidden="true" />}
      </div>
    );
  };

  /** One type in the tile view. */
  const tileType = (id: string, label: string, domId: string) => {
    const isSelected = selectedId === id;
    return (
      <div
        id={domId}
        className={cn(
          "flex h-full items-start gap-1 rounded-md border p-1 motion-safe:transition-colors",
          isSelected ? "border-primary/60 bg-primary/5" : "border-border bg-background",
          highlightRingClass(domId),
        )}
      >
        <button
          type="button"
          onClick={() => selectNode(id)}
          aria-pressed={isSelected}
          className="min-w-0 flex-1 rounded-md px-2 py-1.5 text-left hover:bg-accent/60 focus-visible:outline-hidden focus-visible:ring-2 focus-visible:ring-ring"
        >
          <span className="block wrap-anywhere text-sm font-medium text-foreground">{label}</span>
          <span className="mt-0.5 flex flex-wrap items-baseline gap-x-2 text-xs text-muted-foreground">
            {!isMobile ? <span className="w-full wrap-anywhere text-balance font-mono">{wrapTaxonomyId(id)}</span> : null}
            {counts ? (
              <span className="tabular-nums">
                {formatNodeCount(counts[id] ?? 0)} {countNoun(currentTab, counts[id] ?? 0)}
              </span>
            ) : null}
          </span>
        </button>
        {searchLink(id, label)}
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
          Browse M&amp;A clause families and their standard IDs. Counts cover only labeled agreements.
          Retrieve the taxonomy via{" "}
          <ExternalLink href={endpointDocsUrl} className="text-primary underline underline-offset-4">
            <code className="wrap-anywhere font-mono text-sm">{endpointPath}</code>
          </ExternalLink>.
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
        <div className="grid min-w-0 grid-cols-1 content-start gap-6">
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
                id="taxonomy-search-input"
                disabled={!hydrated}
                value={searchQuery}
                onChange={(event) => {
                  setHasActivatedSearch(true);
                  setSearchQuery(event.target.value);
                }}
                onFocus={() => setHasActivatedSearch(true)}
                placeholder={taxonomySearchPlaceholder}
                className="h-11 pl-10 pr-4 text-base md:text-sm"
                autoComplete="off"
              />
            </div>

            {hasQuery && (
              <div
                className="mt-4"
                aria-live="polite"
                aria-atomic="true"
              >
                {isLoading ? (
                  <div className="space-y-2" role="status" aria-live="polite">
                    <Skeleton className="h-4 w-full" />
                    <Skeleton className="h-4 w-5/6" />
                    <Skeleton className="h-4 w-3/4" />
                  </div>
                ) : searchResults.length === 0 ? (
                  <p className="text-sm text-foreground">{emptySearchMessage}</p>
                ) : (
                  <div className="space-y-2">
                    <p className="text-sm font-medium tabular-nums text-vermilion">
                      {searchResults.length} {searchResults.length === 1 ? "result" : "results"}
                    </p>
                    <ul className="grid grid-cols-1 gap-x-5 sm:grid-cols-2">
                      {orderedResults.map((result) => (
                        <li key={result.id} className="border-t border-border">
                          <button
                            type="button"
                            onClick={() => handleResultClick(result)}
                            className="flex h-full w-full items-start gap-2 py-3 text-left text-sm text-foreground transition-colors hover:bg-muted/60 focus-visible:outline-hidden focus-visible:ring-2 focus-visible:ring-ring"
                            aria-label={`View clause: ${[result.l1, result.l2, result.l3].filter(Boolean).join(" > ")}`}
                          >
                            <Badge
                              variant="outline"
                              className={`min-w-10 shrink-0 justify-center text-[11px] ${getResultLevelStyles(
                                getResultLevel(result),
                              )}`}
                            >
                              {getResultLevel(result)}
                            </Badge>
                            <div className="min-w-0 flex-1 space-y-0.5 wrap-anywhere">
                              <div className="font-medium leading-snug">
                                {renderHighlighted(result.l1)}
                              </div>
                              {result.l2 && (
                                <div className="ml-1 mt-0.5 border-l border-border pl-3">
                                  <div className="leading-snug">{renderHighlighted(result.l2)}</div>
                                  {result.l3 && (
                                    <div className="ml-3 mt-0.5 border-l border-border pl-3 leading-snug">
                                      {renderHighlighted(result.l3)}
                                    </div>
                                  )}
                                </div>
                              )}
                              {!isMobile ? (
                                <div className="text-balance font-mono text-xs text-muted-foreground">
                                  {highlightTaxonomyLabel(result.id, normalizedQueryValue, wrapTaxonomyId)}
                                </div>
                              ) : null}
                            </div>
                          </button>
                        </li>
                      ))}
                    </ul>
                  </div>
                )}
              </div>
            )}
          </section>

          <section aria-labelledby="taxonomy-tree">
            <div className="flex flex-wrap items-end justify-between gap-3">
              <div className="space-y-1">
                <h2 id="taxonomy-tree" className="text-xl">
                  {viewMode === "tree" ? `${treeTitle} View` : treeTitle}
                </h2>
                {!isLoading && taxonomyEntries.length > 0 ? (
                  <p className="text-sm tabular-nums text-muted-foreground">
                    {totals.categories} categories · {totals.groups} groups · {totals.types} types
                  </p>
                ) : null}
              </div>
              <div className="flex flex-wrap items-center gap-3 sm:justify-end">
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
                  value={viewMode}
                  onValueChange={setViewMode}
                  options={VIEW_OPTIONS}
                />
              </div>
            </div>

            <div className="mt-4" aria-busy={isLoading}>
              {error ? (
                <ErrorState variant="card" error={rawError} onRetry={retry} />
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
              ) : viewMode === "tile" ? (
                <Accordion
                  type="multiple"
                  value={openLevel1}
                  onValueChange={setOpenLevel1}
                  className="border-t border-border"
                >
                  {taxonomyEntries.map((entry) => (
                    <AccordionItem
                      key={entry.id}
                      value={entry.id}
                      id={`taxonomy-l1-${entry.id}`}
                      className={`border-border motion-safe:transition-shadow ${highlightRingClass(
                        `taxonomy-l1-${entry.id}`,
                      )}`}
                    >
                      <TileAccordionHeader
                        headingLevel="h3"
                        ariaLabel={`Toggle ${entry.label}`}
                        className="px-2 py-4"
                      >
                        <div className="flex w-full flex-wrap items-center justify-between gap-2">
                          <div className="flex flex-wrap items-center gap-x-3 gap-y-1">
                            <span className="wrap-anywhere text-lg font-semibold tracking-tight text-foreground">
                              {entry.label}
                            </span>
                            {!isMobile ? (
                              <span className="inline-flex min-w-0 items-center gap-1">
                                <span className="wrap-anywhere text-balance font-mono text-[13px] text-muted-foreground">
                                  {wrapTaxonomyId(entry.id)}
                                </span>
                                <CopyButton
                                  value={entry.id}
                                  label="Copy level 1 ID"
                                  className="pointer-events-auto"
                                />
                              </span>
                            ) : null}
                          </div>
                          <div className="flex items-center gap-2">
                            {entry.groupCount > 0 ? (
                              <Badge variant="count">{entry.groupCount} Groups</Badge>
                            ) : null}
                            <Badge variant="count">{entry.typeCount} Types</Badge>
                          </div>
                        </div>
                      </TileAccordionHeader>
                      <AccordionContent className="pb-4 pt-0">
                        <Accordion
                          type="multiple"
                          value={openLevel2ByParent[entry.id] ?? []}
                          onValueChange={(value) => {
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
                                className={`border-border bg-muted/50 motion-safe:transition-shadow ${highlightRingClass(
                                  `taxonomy-l2-${child.id}`,
                                )}`}
                              >
                                <TileAccordionHeader
                                  headingLevel="h4"
                                  ariaLabel={`Toggle ${child.label}`}
                                  className="px-4 py-3"
                                >
                                  <div className="flex w-full flex-wrap items-center justify-between gap-2">
                                    <div className="flex flex-wrap items-center gap-x-3 gap-y-1">
                                      <span className="wrap-anywhere text-sm font-semibold text-foreground">
                                        {child.label}
                                      </span>
                                      {!isMobile ? (
                                        <span className="inline-flex min-w-0 items-center gap-1">
                                          <span className="wrap-anywhere text-balance font-mono text-[11px] text-muted-foreground">
                                            {wrapTaxonomyId(child.id)}
                                          </span>
                                          <CopyButton
                                            value={child.id}
                                            label="Copy level 2 ID"
                                            className="pointer-events-auto"
                                          />
                                        </span>
                                      ) : null}
                                    </div>
                                    <Badge variant="count">{child.children.length} Types</Badge>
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
                  {counts ? (
                    <div className="flex justify-end pb-1 pr-10" aria-hidden="true">
                      <Eyebrow>{currentTab === "tax" ? "Clauses" : "Sections"}</Eyebrow>
                    </div>
                  ) : null}
                  <ul className="@container divide-y divide-border">
                    {taxonomyEntries.map((entry) => (
                      <li key={entry.id} className="py-3 first:pt-0">
                        {treeRow(entry.id, entry.label, 1, `taxonomy-l1-${entry.id}`)}
                        <ul className="ml-3 mt-1 space-y-1 border-l border-border pl-3">
                          {entry.children.map((child) => (
                            <li key={child.id}>
                              {treeRow(
                                child.id,
                                child.label,
                                2,
                                `taxonomy-l2-${child.id}`,
                                child.children.length === 0,
                              )}
                              {child.children.length > 0 ? (
                                <ul className="ml-3 mt-0.5 space-y-0.5 border-l border-border pl-3">
                                  {child.children.map((leaf) => (
                                    <li key={leaf.id}>
                                      {treeRow(leaf.id, leaf.label, 3, `taxonomy-l3-${leaf.id}`)}
                                    </li>
                                  ))}
                                </ul>
                              ) : null}
                            </li>
                          ))}
                        </ul>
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
            <div className="sticky top-24 max-h-[calc(100vh-7rem)] overflow-y-auto border-l border-border bg-muted/50 p-5">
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
