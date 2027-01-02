// @vitest-environment jsdom
import { afterEach, describe, expect, it, vi } from "vitest";
import type { TaxClauseSearchResult } from "@shared/tax-clauses";
import {
  buildCompareHref,
  compareOriginSearch,
  comparisonOnReturn,
  editComparison,
  loadCompareClauses,
  loadCompareSelection,
  saveCompareSelection,
  showComparison,
  stashCompareClauses,
} from "./tax-compare-handoff";

afterEach(() => {
  vi.restoreAllMocks();
  window.sessionStorage.clear();
});

describe("tax compare origin", () => {
  it("carries the originating search through the compare link", () => {
    const href = buildCompareHref("/search?mode=tax&standard_id=t1&year=2023");
    const url = new URL(href, "https://example.test");
    expect(url.pathname).toBe("/compare/tax");
    const from = url.searchParams.get("from");
    expect(from).toBe("/search?mode=tax&standard_id=t1&year=2023");
    expect(compareOriginSearch(from)).toBe("/search?mode=tax&standard_id=t1&year=2023");
  });

  it("falls back to the tax search for missing or unsafe origins", () => {
    expect(buildCompareHref(null)).toBe("/compare/tax");
    for (const from of [null, "", "//evil.test", "/\t/evil.test", "/favorites", "https://evil.test/search"]) {
      expect(compareOriginSearch(from)).toBe("/search?mode=tax");
    }
  });
});

describe("tax compare handoff", () => {
  const clauses = ["c1", "c2"].map(id => ({ id, tax_standard_ids: ["transfer"] })) as TaxClauseSearchResult[];

  function reload() {
    vi.resetModules();
    return import("./tax-compare-handoff");
  }

  it("keeps a separate selection on each visit, even after removal or clearing", () => {
    const first = stashCompareClauses(clauses);
    const second = stashCompareClauses(clauses);
    expect(first).not.toBe(second);
    const edited = stashCompareClauses(clauses.slice(1), first);
    expect(loadCompareClauses(edited)).toEqual([clauses[1]]);
    expect(loadCompareClauses(first)).toEqual([]);
    stashCompareClauses([], edited);
    expect(loadCompareClauses(edited)).toEqual([]);
    expect(loadCompareClauses(second)).toEqual(clauses);
  });

  it("removes an edited clause from the search's selection, even when Back comes before the page updates", () => {
    const first = stashCompareClauses(clauses, undefined, { searchKey: "search", owner: "u1", selected: ["c1", "c2"] });
    showComparison(first);
    saveCompareSelection(first, "u1", 0, ["c1", "c2", "added later"]);
    saveCompareSelection(first, "u2", 0, ["another account"]);
    const edited = editComparison(first, clauses.slice(1), first);
    expect(comparisonOnReturn("search", undefined)).toBe(edited);
    expect(comparisonOnReturn("later visit", undefined)).toBeNull();
    expect(loadCompareSelection(edited, "u1", 0)).toEqual(["c2", "added later"]);
    expect(loadCompareSelection(edited, "u2", 0)).toBeNull();
  });

  it("gives a selection from before the session check only to the account that the check confirms", async () => {
    const store = await reload();
    const trip = { searchKey: "search", owner: store.unconfirmedOwner(0), selected: ["c1"] };
    const id = store.stashCompareClauses(clauses, undefined, trip);
    // The draft key changes with the account.
    expect(store.loadCompareSelection(id, "u2", 1)).toBeNull();
    expect((await reload()).loadCompareSelection(id, "u2", 0)).toBeNull();
    expect(store.loadCompareSelection(id, "u1", 0)).toEqual(["c1"]);

    // Once it is back on the search, it belongs to that account for good.
    store.saveCompareSelection(id, "u1", 0, ["c2"]);
    const reloaded = await reload();
    expect(reloaded.loadCompareSelection(id, "u1", 0)).toEqual(["c2"]);
    expect(reloaded.loadCompareSelection(id, "u2", 0)).toBeNull();
  });

  it("never falls back to a newer selection for missing, evicted, or corrupt entries", () => {
    const keys = Array.from({ length: 9 }, () => stashCompareClauses(clauses));
    expect(loadCompareClauses("")).toEqual([]);
    expect(loadCompareClauses(keys[0])).toEqual([]);
    expect(loadCompareClauses(keys[1])).toEqual(clauses);
    const key = "pandects.taxCompare.v2";
    window.sessionStorage.setItem(key, "{not json");
    expect(loadCompareClauses(keys[1])).toEqual([]);
    window.sessionStorage.setItem(key, JSON.stringify([{ id: keys[1], clauses: [null] }]));
    expect(loadCompareClauses(keys[1])).toEqual([]);
  });

  it("saves the newest comparison across reloads when only one fits", async () => {
    const store = await reload();
    const first = store.stashCompareClauses(clauses);
    const write = Storage.prototype.setItem;
    vi.spyOn(Storage.prototype, "setItem").mockImplementation(function (this: Storage, key, value) {
      if (JSON.parse(value).length > 1) throw new DOMException("full", "QuotaExceededError");
      write.call(this, key, value);
    });
    const second = store.stashCompareClauses(clauses.slice(1));
    const reloaded = await reload();
    expect(reloaded.loadCompareClauses(second)).toEqual([clauses[1]]);
    expect(reloaded.loadCompareClauses(first)).toEqual([]);
  });

  it("does not resurrect removed clauses on reload if a write fails", async () => {
    const { stashCompareClauses, loadCompareClauses } = await reload();
    const first = stashCompareClauses(clauses);
    vi.spyOn(Storage.prototype, "setItem").mockImplementation(() => {
      throw new DOMException("full", "QuotaExceededError");
    });
    const edited = stashCompareClauses(clauses.slice(1), first);
    expect(loadCompareClauses(edited)).toEqual([clauses[1]]);
    vi.restoreAllMocks();
    const reloaded = await reload();
    expect(reloaded.loadCompareClauses(edited)).toEqual([]);
  });

  it("keeps separate selections in memory when storage refuses access", async () => {
    const { stashCompareClauses, loadCompareClauses } = await reload();
    const refuse = () => {
      throw new DOMException("blocked", "SecurityError");
    };
    vi.spyOn(Storage.prototype, "getItem").mockImplementation(refuse);
    vi.spyOn(Storage.prototype, "setItem").mockImplementation(refuse);
    const first = stashCompareClauses(clauses);
    const second = stashCompareClauses(clauses.slice(1));
    expect(loadCompareClauses(first)).toEqual(clauses);
    expect(loadCompareClauses(second)).toEqual([clauses[1]]);
  });
});
