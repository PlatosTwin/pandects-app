import { useId, useMemo, useRef, useState, type KeyboardEvent, type ReactNode } from "react";
import { Check, ChevronDown, ChevronRight, Search, X } from "lucide-react";
import { cn } from "@/lib/utils";
import { Button } from "@/components/ui/button";
import { Popover, PopoverContent, PopoverTrigger } from "@/components/ui/popover";
import { ReferenceLink } from "@/components/ui/reference-link";
import { Sheet, SheetContent, SheetTitle, SheetTrigger } from "@/components/ui/sheet";
import { useIsMobile } from "@/hooks/use-mobile";
import { withDescendantIds } from "@/lib/clause-type-index";
import type { ClauseTypeNode, ClauseTypeTree } from "@/lib/clause-types";
import { normalizeForTaxonomySearch, taxonomyMatcher } from "@/lib/taxonomy-search";

type TreeValue = ClauseTypeTree[string];

function isNode(value: TreeValue): value is ClauseTypeNode {
  return typeof value === "object" && value !== null && Object.prototype.hasOwnProperty.call(value, "id");
}

function childrenOf(value: TreeValue): ClauseTypeTree | null {
  if (typeof value === "string") return null;
  if (isNode(value)) return value.children ?? null;
  return value;
}

function nodeIdOf(value: TreeValue): string | null {
  if (typeof value === "string") return value;
  if (isNode(value)) return value.id;
  return null;
}

function isLeaf(value: TreeValue): boolean {
  const children = childrenOf(value);
  return children === null || Object.keys(children).length === 0;
}

/** Selectable ids under a tree value (the value itself when it is a leaf). */
export function leafIdsOf(value: TreeValue): string[] {
  if (isLeaf(value)) {
    const id = nodeIdOf(value);
    return id ? [id] : [];
  }
  return Object.values(childrenOf(value) ?? {}).flatMap(leafIdsOf);
}

/** Every id in a subtree, the value's own id included. */
function subtreeIds(value: TreeValue): string[] {
  const id = nodeIdOf(value);
  const below = Object.values(childrenOf(value) ?? {}).flatMap(subtreeIds);
  return id ? [id, ...below] : below;
}

/** The ids that select a whole subtree: its own id, or its children's when it has none. */
function coveringIds(value: TreeValue): string[] {
  const id = nodeIdOf(value);
  return id ? [id] : Object.values(childrenOf(value) ?? {}).flatMap(coveringIds);
}

/**
 * The ids to toggle when the entry at the end of `chain` (root first) is
 * clicked. Search counts a selected parent as all of its descendants, and a
 * section can carry the parent's own id, so a category is selected by its own
 * id. Clearing an entry below a selected parent replaces that parent with the
 * entries beside the cleared one.
 */
export function idsToToggle(chain: readonly TreeValue[], selected: ReadonlySet<string>): string[] {
  const last = chain.length - 1;
  const target = chain[last];
  const top = chain.findIndex((value) => {
    const id = nodeIdOf(value);
    return id !== null && selected.has(id);
  });
  const isCovered = top >= 0 || fullySelected(target, selected);

  const next = new Set(selected);
  subtreeIds(target).forEach((id) => next.delete(id));
  if (!isCovered) {
    coveringIds(target).forEach((id) => next.add(id));
  } else if (top >= 0) {
    for (let depth = top; depth < last; depth += 1) {
      const id = nodeIdOf(chain[depth]);
      if (id) next.delete(id);
      for (const sibling of Object.values(childrenOf(chain[depth]) ?? {})) {
        if (sibling !== chain[depth + 1]) coveringIds(sibling).forEach((each) => next.add(each));
      }
    }
  }
  return [
    ...[...selected].filter((id) => !next.has(id)),
    ...[...next].filter((id) => !selected.has(id)),
  ];
}

function fullySelected(value: TreeValue, selected: ReadonlySet<string>): boolean {
  const id = nodeIdOf(value);
  if (id && selected.has(id)) return true;
  const children = Object.values(childrenOf(value) ?? {});
  return children.length > 0 && children.every((child) => fullySelected(child, selected));
}

interface LeafMatch {
  key: string;
  id: string;
  path: string[];
  /** Tree values from the root to the leaf. */
  chain: TreeValue[];
}

function searchLeaves(
  tree: ClauseTypeTree,
  isMatch: (normalized: string) => boolean,
  path: string[] = [],
  chain: TreeValue[] = [],
): LeafMatch[] {
  const matches: LeafMatch[] = [];
  for (const [key, value] of Object.entries(tree)) {
    if (isLeaf(value)) {
      const id = nodeIdOf(value);
      if (id && [[...path, key].join(" "), id].some((text) => isMatch(normalizeForTaxonomySearch(text)))) {
        matches.push({ key, id, path, chain: [...chain, value] });
      }
    } else {
      const children = childrenOf(value);
      if (children) {
        matches.push(...searchLeaves(children, isMatch, [...path, key], [...chain, value]));
      }
    }
  }
  return matches;
}

export interface NestedCheckboxTreeProps {
  data: ClauseTypeTree;
  selectedValues: string[];
  onToggle: (value: string) => void;
  labelById?: Record<string, string>;
  /** Plural noun for placeholders, e.g. "clause types" or "tax clause types". */
  noun: string;
  isLoading?: boolean;
  /** Clears the whole selection. */
  onClear?: () => void;
  onDone?: () => void;
  taxonomyHref?: string;
  className?: string;
}

const activeRule = "relative before:absolute before:inset-y-2 before:left-0 before:w-0.5 before:bg-vermilion";

/**
 * Searchable taxonomy tree: a type-ahead over leaf labels, a browsable tree
 * with tri-state category checkboxes, and the current selection as chips.
 */
export function NestedCheckboxTree({
  data,
  selectedValues,
  onToggle,
  labelById,
  noun,
  isLoading = false,
  onClear,
  onDone,
  taxonomyHref,
  className,
}: NestedCheckboxTreeProps) {
  const [expanded, setExpanded] = useState<Record<string, boolean>>({});
  const [folded, setFolded] = useState<ReadonlySet<string>>(new Set());
  const [searchTerm, setSearchTerm] = useState("");
  const [highlighted, setHighlighted] = useState(0);
  const listId = useId();
  const searchField = useRef<HTMLInputElement>(null);
  const selected = useMemo(() => new Set(selectedValues), [selectedValues]);
  // A selected parent covers its descendants, so their boxes show as checked.
  const covered = useMemo(
    () => new Set(withDescendantIds(data, selectedValues)),
    [data, selectedValues],
  );
  const hits = useMemo(
    () => (searchTerm.trim() ? searchLeaves(data, taxonomyMatcher(searchTerm)) : []),
    [data, searchTerm],
  );
  const matches = hits.filter(({ path }) => !folded.has(path[0]));
  const indexByHit = new Map(matches.map((match, index) => [match, index]));
  // Keep earlier selections removable without repeating a visible checked row.
  const chips = onDone
    ? selectedValues.filter((id) => !matches.some((match) => match.id === id))
    : selectedValues;

  const changeSearch = (value: string) => {
    setSearchTerm(value);
    setFolded(new Set());
    setHighlighted(0);
    const list = document.getElementById(listId);
    if (list) list.scrollTop = 0;
  };

  const toggle = (chain: readonly TreeValue[]) => {
    for (const id of idsToToggle(chain, selected)) onToggle(id);
  };

  const matchId = (index: number) => `${listId}-match-${index}`;
  const onSearchKeyDown = (event: KeyboardEvent<HTMLInputElement>) => {
    if (event.nativeEvent.isComposing) return;
    if (event.key === "Escape" && searchTerm) {
      // Clear the query first; a second Escape closes the popover.
      event.stopPropagation();
      changeSearch("");
      return;
    }
    if (matches.length === 0) return;
    if (event.key === "ArrowDown" || event.key === "ArrowUp") {
      event.preventDefault();
      const step = event.key === "ArrowDown" ? 1 : -1;
      const next = (highlighted + step + matches.length) % matches.length;
      setHighlighted(next);
      document.getElementById(matchId(next))?.scrollIntoView({ block: "nearest" });
    } else if (event.key === "Enter") {
      event.preventDefault();
      const match = matches[Math.min(highlighted, matches.length - 1)];
      if (match) toggle(match.chain);
    }
  };

  const renderTree = (
    tree: ClauseTypeTree,
    level: number,
    path: string[],
    parents: TreeValue[],
  ): ReactNode[] =>
    Object.keys(tree)
      .sort()
      .map((key) => {
        const value = tree[key];
        const chain = [...parents, value];
        const expandKey = [...path, key].join(".");
        const indent = level === 0 ? "" : "ml-4 sm:ml-5";
        if (isLeaf(value)) {
          const id = nodeIdOf(value);
          if (!id) return null;
          return (
            <label
              key={expandKey}
              className={cn(
                "flex min-h-11 cursor-pointer items-center gap-2 rounded-sm px-2 py-1.5 text-sm hover:bg-accent/60 focus-within:bg-accent/60 md:min-h-9",
                indent,
                covered.has(id) && [activeRule, "font-semibold text-primary"],
              )}
            >
              <input
                type="checkbox"
                checked={covered.has(id)}
                onChange={() => toggle(chain)}
                className="size-4 shrink-0 rounded border-input accent-primary"
              />
              <span className="wrap-anywhere">{key}</span>
            </label>
          );
        }
        const ids = leafIdsOf(value);
        const allSelected = ids.length > 0 && ids.every((id) => covered.has(id));
        const someSelected = subtreeIds(value).some((id) => covered.has(id));
        const isOpen = Boolean(expanded[expandKey]);
        const children = childrenOf(value);
        return (
          <div key={expandKey} className={indent}>
            <div className={cn("flex items-center gap-1 rounded-sm px-1 text-sm hover:bg-accent/50", allSelected && activeRule)}>
              <button
                type="button"
                onClick={() => setExpanded((prev) => ({ ...prev, [expandKey]: !prev[expandKey] }))}
                className="inline-flex size-11 shrink-0 items-center justify-center rounded-md text-muted-foreground hover:bg-muted hover:text-foreground focus-visible:outline-hidden focus-visible:ring-2 focus-visible:ring-ring md:size-8"
                aria-expanded={isOpen}
                aria-label={isOpen ? `Collapse ${key}` : `Expand ${key}`}
              >
                {isOpen ? (
                  <ChevronDown className="h-4 w-4" aria-hidden="true" />
                ) : (
                  <ChevronRight className="h-4 w-4" aria-hidden="true" />
                )}
              </button>
              <label className="flex min-h-11 min-w-0 flex-1 cursor-pointer items-center gap-2 md:min-h-9">
                <input
                  type="checkbox"
                  checked={allSelected}
                  ref={(input) => {
                    if (input) input.indeterminate = someSelected && !allSelected;
                  }}
                  onChange={() => toggle(chain)}
                  className="h-4 w-4 shrink-0 rounded border-input accent-primary"
                />
                <span className={cn("wrap-anywhere", level === 0 ? "font-semibold" : "font-medium", allSelected && "text-primary")}>{key}</span>
              </label>
            </div>
            {isOpen && children ? <div>{renderTree(children, level + 1, [...path, key], chain)}</div> : null}
          </div>
        );
      });

  return (
    <div className={cn("flex min-h-0 flex-col gap-3", className)}>
      <div className="relative shrink-0">
        <Search
          className="pointer-events-none absolute left-3 top-1/2 h-4 w-4 -translate-y-1/2 text-muted-foreground"
          aria-hidden="true"
        />
        <input
          ref={searchField}
          type="text"
          value={searchTerm}
          onChange={(event) => changeSearch(event.target.value)}
          onKeyDown={onSearchKeyDown}
          aria-label={`Search ${noun}`}
          aria-controls={listId}
          aria-activedescendant={matches[highlighted] ? matchId(highlighted) : undefined}
          placeholder={`Search ${noun}…`}
          className="block h-11 w-full rounded-md border border-input bg-background pl-9 pr-10 text-base placeholder:text-muted-foreground focus:outline-hidden focus-visible:ring-2 focus-visible:ring-ring md:h-10 md:text-sm"
        />
        {searchTerm ? (
          <button
            type="button"
            aria-label="Clear clause type search"
            className="absolute right-0 top-0 inline-flex size-11 items-center justify-center text-muted-foreground hover:text-foreground md:size-10"
            onClick={() => {
              changeSearch("");
              searchField.current?.focus();
            }}
          >
            <X className="size-4" aria-hidden="true" />
          </button>
        ) : null}
      </div>

      <p role="status" className="sr-only">
        {searchTerm.trim() && !isLoading ? (hits.length === 1 ? "1 match" : `${hits.length} matches`) : ""}
      </p>

      <div id={listId} className="min-h-0 flex-1 overflow-y-auto overscroll-contain pr-1">
        {isLoading ? (
          <p className="px-2 py-6 text-center text-sm text-muted-foreground">Loading {noun}…</p>
        ) : searchTerm.trim() ? (
          hits.length === 0 ? (
            <p className="px-2 py-6 text-center text-sm text-muted-foreground">
              No {noun} match “{searchTerm.trim()}”.
            </p>
          ) : (
            <ul aria-label={`Matching ${noun}`}>
              {hits.map((match, i) => {
                const isSelected = covered.has(match.id);
                const index = indexByHit.get(match);
                const previous = hits[i - 1]?.path;
                const [family, ...groups] = match.path;
                const isFirst = family && previous?.[0] !== family;
                const isFolded = folded.has(family);
                if (isFolded && !isFirst) return null;
                return (
                  <li key={JSON.stringify([...match.path, match.key])}>
                    {isFirst ? (
                      <button
                        type="button"
                        className={cn(
                          "flex min-h-11 w-full items-center gap-2 rounded-sm text-left text-sm font-semibold hover:bg-muted/60 md:min-h-9",
                          i > 0 && "mt-3 border-t border-border pt-2",
                        )}
                        aria-expanded={!isFolded}
                        onClick={() => {
                          const next = new Set(folded);
                          if (isFolded) next.delete(family);
                          else next.add(family);
                          setFolded(next);
                          setHighlighted(0);
                        }}
                      >
                        <ChevronRight className={cn("size-4 shrink-0", !isFolded && "rotate-90")} aria-hidden="true" />
                        {family}
                      </button>
                    ) : null}
                    {index !== undefined ? (
                      <div className={family ? "ml-5" : undefined}>
                        {groups.map((group, j) => {
                          if (match.path.slice(0, j + 2).every((part, k) => previous?.[k] === part)) return null;
                          return (
                            <div key={j} className="py-2 pl-1 text-sm font-medium wrap-anywhere text-muted-foreground">
                              {group}
                            </div>
                          );
                        })}
                        <button
                          type="button"
                          id={matchId(index)}
                          aria-pressed={isSelected}
                          onClick={() => toggle(match.chain)}
                          onMouseEnter={() => setHighlighted(index)}
                          className={cn(
                            "flex min-h-11 items-center gap-2 rounded-sm px-2 py-1.5 text-left text-sm focus-visible:outline-hidden focus-visible:ring-2 focus-visible:ring-inset focus-visible:ring-ring md:min-h-9",
                            groups.length ? "ml-2 w-[calc(100%-0.5rem)]" : "w-full",
                            index === highlighted && "bg-muted/60",
                            isSelected && [activeRule, "font-semibold text-primary"],
                          )}
                        >
                          <span className="min-w-0 flex-1 wrap-anywhere">{match.key}</span>
                          {isSelected ? <Check className="size-4 shrink-0" aria-hidden="true" /> : null}
                        </button>
                      </div>
                    ) : null}
                  </li>
                );
              })}
            </ul>
          )
        ) : (
          renderTree(data, 0, [], [])
        )}
      </div>

      {chips.length > 0 ? (
        <div className="shrink-0 border-t border-border pt-2">
          {!onDone ? (
            <div className="mb-2 flex items-center justify-between gap-2">
              <span className="text-xs font-medium text-muted-foreground">
                Selected ({selectedValues.length})
              </span>
              {onClear ? (
                <button
                  type="button"
                  onClick={onClear}
                  className="text-xs font-medium text-primary hover:underline focus-visible:outline-hidden focus-visible:ring-2 focus-visible:ring-ring"
                >
                  Clear
                </button>
              ) : null}
            </div>
          ) : null}
          <div className="flex max-h-16 flex-wrap gap-1.5 overflow-y-auto">
            {chips.map((value) => {
              const label = labelById?.[value] ?? "Unknown clause type";
              return (
                <button
                  key={value}
                  type="button"
                  onClick={() => onToggle(value)}
                  className="inline-flex max-w-full items-center gap-1 rounded-md border border-border bg-muted/40 px-2 py-1 text-xs text-foreground hover:bg-accent focus-visible:outline-hidden focus-visible:ring-2 focus-visible:ring-ring"
                  aria-label={`Remove ${label}`}
                >
                  <span className="truncate">{label}</span>
                  <X className="h-3 w-3 shrink-0" aria-hidden="true" />
                </button>
              );
            })}
          </div>
        </div>
      ) : null}
      {onDone ? (
        <div className="flex shrink-0 flex-wrap items-center gap-x-3 gap-y-1 border-t border-border pt-2 text-sm">
          {taxonomyHref ? (
            <ReferenceLink to={taxonomyHref} className="py-2 text-xs font-medium text-primary hover:underline">
              View taxonomy
            </ReferenceLink>
          ) : null}
          <div className="ml-auto flex items-center gap-2">
            {onClear && selectedValues.length ? (
              <Button size="sm" variant="ghost" type="button" onClick={onClear} className="px-1.5 text-muted-foreground">Clear</Button>
            ) : null}
            <Button size="sm" type="button" onClick={onDone} className="h-11 md:h-9">
              {selectedValues.length ? `Done (${selectedValues.length})` : "Done"}
            </Button>
          </div>
        </div>
      ) : null}
    </div>
  );
}

export interface NestedCheckboxFilterProps extends Omit<NestedCheckboxTreeProps, "className" | "onDone"> {
  /** Dialog title and accessible name for a selected filter. */
  label: string;
  /** Text when nothing is selected, e.g. "Choose clause types". */
  placeholder: string;
  disabled?: boolean;
  className?: string;
  triggerClassName?: string;
}

/** Show the same picker in a desktop popover and a bottom sheet on phones. */
export function NestedCheckboxFilter({
  label,
  placeholder,
  isLoading = false,
  disabled = false,
  className,
  triggerClassName,
  ...treeProps
}: NestedCheckboxFilterProps) {
  const [open, setOpen] = useState(false);
  const { selectedValues, labelById } = treeProps;
  const summary =
    selectedValues.length === 0
      ? placeholder
      : selectedValues.length === 1
        ? (labelById?.[selectedValues[0]] ?? "1 selected")
        : `${labelById?.[selectedValues[0]] ?? "1 type"} +${selectedValues.length - 1}`;

  const isMobile = useIsMobile();
  const sheetTitle = useRef<HTMLHeadingElement>(null);
  const trigger = (
    <button
      type="button"
      disabled={disabled}
      aria-label={selectedValues.length ? `${label}: ${summary}` : placeholder}
      className={cn(
        "flex h-11 w-full min-w-0 items-center justify-between gap-2 rounded-lg border border-input bg-background px-3 text-left text-sm text-foreground transition-colors md:h-10",
        "hover:bg-accent/40 focus-visible:outline-hidden focus-visible:ring-2 focus-visible:ring-ring focus-visible:ring-offset-2 focus-visible:ring-offset-background disabled:cursor-not-allowed disabled:opacity-50",
        triggerClassName,
      )}
    >
      <span className="truncate">{isLoading && selectedValues.length === 0 ? "Loading…" : summary}</span>
      <ChevronDown
        className={cn("h-4 w-4 shrink-0 text-muted-foreground transition-transform", open && "rotate-180")}
        aria-hidden="true"
      />
    </button>
  );

  const tree = <NestedCheckboxTree {...treeProps} isLoading={isLoading} onDone={() => setOpen(false)} className="min-h-0 flex-auto" />;
  // Radix handles Escape before the search input can clear its text.
  const onEscapeKeyDown = (event: globalThis.KeyboardEvent) => {
    if (event.target instanceof HTMLInputElement && event.target.type === "text" && event.target.value) {
      event.preventDefault();
    }
  };
  return (
    <div className={className}>
      {isMobile ? (
        <Sheet open={open} onOpenChange={setOpen}>
          <SheetTrigger asChild>{trigger}</SheetTrigger>
          <SheetContent
            side="bottom"
            aria-describedby={undefined}
            onEscapeKeyDown={onEscapeKeyDown}
            onOpenAutoFocus={(event) => {
              // Keep the keyboard off the list until the user starts a search.
              event.preventDefault();
              sheetTitle.current?.focus();
            }}
            className="flex h-[min(38rem,92dvh)] flex-col gap-3 overflow-hidden rounded-t-2xl px-4 pt-0 pb-[max(0.75rem,env(safe-area-inset-bottom))]"
          >
            <SheetTitle ref={sheetTitle} tabIndex={-1} className="-mx-4 shrink-0 border-b px-5 py-4 pr-14 text-base">
              {label}
            </SheetTitle>
            {tree}
          </SheetContent>
        </Sheet>
      ) : (
        <Popover open={open} onOpenChange={setOpen}>
          <PopoverTrigger asChild>{trigger}</PopoverTrigger>
          <PopoverContent
            align="start"
            aria-label={label}
            onEscapeKeyDown={onEscapeKeyDown}
            className="flex max-h-[min(35rem,var(--radix-popover-content-available-height))] w-[min(28rem,calc(100vw-2rem))] flex-col p-3"
          >
            {tree}
          </PopoverContent>
        </Popover>
      )}
    </div>
  );
}
