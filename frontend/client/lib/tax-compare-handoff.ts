import type { TaxClauseSearchResult } from "@shared/tax-clauses";
import { safeOriginPath } from "@/lib/agreement-links";
import { readSessionStorage, removeSessionStorage, writeSessionStorage } from "@/lib/storage";

/** Where the compare page's Back goes when it has no originating search. */
export const DEFAULT_COMPARE_ORIGIN = "/search?mode=tax";

/** `/compare/tax`, carrying the originating search so Back restores it. */
export function buildCompareHref(fromSearch: string | null | undefined): string {
  const from = compareOriginSearch(fromSearch);
  return from === DEFAULT_COMPARE_ORIGIN
    ? "/compare/tax"
    : `/compare/tax?${new URLSearchParams({ from }).toString()}`;
}

/** The `from` search path when it is a safe `/search` path, else the tax search. */
export function compareOriginSearch(from: string | null | undefined): string {
  const safe = safeOriginPath(from);
  return safe && /^\/search(?:[?#]|$)/.test(safe) ? safe : DEFAULT_COMPARE_ORIGIN;
}

export const TAX_COMPARE_MIN = 2;
export const TAX_COMPARE_MAX = 50;

const STORAGE_KEY = "pandects.taxCompare.v2";
const MAX_COMPARISONS = 8;

/** The tax search that opened a comparison, so that its selection can return. */
interface CompareTrip {
  /** History key of the search page. */
  searchKey: string;
  /** User id, null for a guest, or `unconfirmedOwner`. No other account gets the selection. */
  owner: string | null;
  /** Clauses that the user last left selected on that search. */
  selected: string[];
}

interface Comparison {
  id: string;
  clauses: TaxClauseSearchResult[];
  trip?: CompareTrip;
}

// Keep large clause bodies out of browser history. When storage is blocked or
// full, comparisons still work for the lifetime of this document.
let inMemory: Comparison[] | null = null;

function recentComparisons(): Comparison[] {
  if (inMemory) return inMemory;
  const raw = readSessionStorage(STORAGE_KEY);
  if (!raw) return [];
  try {
    const saved: unknown = JSON.parse(raw);
    if (!Array.isArray(saved)) return [];
    return saved.filter((item: Comparison) =>
      typeof item?.id === "string" && Array.isArray(item.clauses) &&
      item.clauses.every(c => typeof c?.id === "string" && Array.isArray(c.tax_standard_ids)),
    );
  } catch {
    return [];
  }
}

const documentId = Math.random();

/**
 * The owner before the session check answers: the account that it confirms.
 * The draft key (use-draft-owner) stays the same for the first account that is
 * confirmed and changes for any later one. A reload starts the keys again, so a
 * stored one is not enough.
 */
export function unconfirmedOwner(draftKey: number): string {
  return `unconfirmed:${documentId}:${draftKey}`;
}

function isOwnTrip(trip: CompareTrip | undefined, owner: string | null, draftKey: number): trip is CompareTrip {
  return trip?.owner === owner || trip?.owner === unconfirmedOwner(draftKey);
}

export function stashCompareClauses(
  clauses: TaxClauseSearchResult[], replacing?: string, trip?: CompareTrip,
): string {
  // Never reuse a key, even for edits. A failed write must not restore removed
  // clauses when the browser reloads the page.
  const id = crypto.randomUUID();
  const recent = recentComparisons().filter(item => item.id !== replacing);
  if (clauses.length) recent.unshift({ id, clauses, trip });
  removeSessionStorage("pandects.taxCompare.v1");
  save(recent.slice(0, MAX_COMPARISONS));
  return id;
}

function save(next: Comparison[]): void {
  // Large selections can exhaust the tab's quota. Save the newest entries
  // that fit and keep the rest available until the document reloads.
  inMemory = next;
  const toSave = next.slice();
  do {
    const encoded = JSON.stringify(toSave);
    writeSessionStorage(STORAGE_KEY, encoded);
    if (readSessionStorage(STORAGE_KEY) === encoded) {
      if (toSave.length === next.length) inMemory = null;
      break;
    }
    toSave.pop();
  } while (toSave.length);
}

/** Store a comparison with some clauses removed. They also leave the search's selection. */
export function editComparison(shown: string, clauses: TaxClauseSearchResult[], replacing?: string): string {
  const comparison = recentComparisons().find(item => item.id === shown);
  const kept = new Set(clauses.map(clause => clause.id));
  const removed = new Set(comparison?.clauses.map(clause => clause.id).filter(id => !kept.has(id)));
  const trip = comparison?.trip && {
    ...comparison.trip,
    selected: comparison.trip.selected.filter(id => !removed.has(id)),
  };
  const edited = stashCompareClauses(clauses, replacing, trip);
  // Back can come before the page shows the edit.
  if (lastShown === shown) lastShown = edited;
  return edited;
}

export function loadCompareClauses(id: string): TaxClauseSearchResult[] {
  if (!id) return [];
  return recentComparisons().find(item => item.id === id)?.clauses ?? [];
}

// The comparison that this tab showed last, like the reader's return point in
// search-return.tsx. The compare page sets it on every visit.
let lastShown: string | null = null;

export function showComparison(id: string | null): void {
  lastShown = id;
}

/**
 * The comparison that the user returns from when a search page opens: by browser
 * Back to the same history entry, or by the compare page's link.
 */
export function comparisonOnReturn(
  /** History key, when the browser's Back or Forward opened the search. */
  historyKey: string | null,
  fromComparison: string | undefined,
): string | null {
  const shown = recentComparisons().find(item => item.id === lastShown);
  if (!shown?.trip) return null;
  return historyKey === shown.trip.searchKey || fromComparison === shown.id ? shown.id : null;
}

/** Clauses to select again, or null when the comparison is another account's. */
export function loadCompareSelection(id: string, owner: string | null, draftKey: number): string[] | null {
  const trip = recentComparisons().find(item => item.id === id)?.trip;
  return isOwnTrip(trip, owner, draftKey) ? trip.selected : null;
}

export function saveCompareSelection(id: string, owner: string | null, draftKey: number, selected: string[]): void {
  save(recentComparisons().map(item =>
    item.id === id && isOwnTrip(item.trip, owner, draftKey) ? { ...item, trip: { ...item.trip, owner, selected } } : item,
  ));
}
