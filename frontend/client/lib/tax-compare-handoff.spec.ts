// @vitest-environment jsdom
import { afterEach, describe, expect, it, vi } from "vitest";
import type { TaxClauseSearchResult } from "@shared/tax-clauses";
import {
  buildCompareHref,
  clearCompareClauses,
  compareOriginSearch,
  loadCompareClauses,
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
  const clauses = [{ id: "c1" }, { id: "c2" }] as unknown as TaxClauseSearchResult[];

  it("stashes, loads and clears the selected clauses", () => {
    stashCompareClauses(clauses);
    expect(loadCompareClauses()).toEqual(clauses);
    clearCompareClauses();
    expect(loadCompareClauses()).toEqual([]);
  });

  it("drops a corrupt stash", () => {
    window.sessionStorage.setItem("pandects.taxCompare.v1", "{not json");
    expect(loadCompareClauses()).toEqual([]);
    expect(window.sessionStorage.getItem("pandects.taxCompare.v1")).toBeNull();
  });

  it("leaves no earlier selection behind when the new stash cannot be written", () => {
    stashCompareClauses([{ id: "old-a" }, { id: "old-b" }] as unknown as TaxClauseSearchResult[]);
    vi.spyOn(Storage.prototype, "setItem").mockImplementation(() => {
      throw new DOMException("full", "QuotaExceededError");
    });
    stashCompareClauses(clauses);
    vi.restoreAllMocks();
    expect(loadCompareClauses()).toEqual([]);
  });

  it("does not throw when session storage refuses access", () => {
    const refuse = () => {
      throw new DOMException("full", "QuotaExceededError");
    };
    vi.spyOn(Storage.prototype, "getItem").mockImplementation(refuse);
    vi.spyOn(Storage.prototype, "setItem").mockImplementation(refuse);
    vi.spyOn(Storage.prototype, "removeItem").mockImplementation(refuse);
    expect(() => stashCompareClauses(clauses)).not.toThrow();
    expect(loadCompareClauses()).toEqual([]);
    expect(() => clearCompareClauses()).not.toThrow();
  });
});
