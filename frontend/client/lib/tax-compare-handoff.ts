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

interface Comparison {
  id: string;
  clauses: TaxClauseSearchResult[];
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

export function stashCompareClauses(clauses: TaxClauseSearchResult[], replacing?: string): string {
  // Never reuse a key, even for edits. A failed write must not restore removed
  // clauses when the browser reloads the page.
  const id = crypto.randomUUID();
  const recent = recentComparisons().filter(item => item.id !== replacing);
  if (clauses.length) recent.unshift({ id, clauses });
  const next = recent.slice(0, MAX_COMPARISONS);
  removeSessionStorage("pandects.taxCompare.v1");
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
  return id;
}

export function loadCompareClauses(id: string): TaxClauseSearchResult[] {
  if (!id) return [];
  return recentComparisons().find(item => item.id === id)?.clauses ?? [];
}
