import { describe, expect, it } from "vitest";
import { parseSearchMode } from "@shared/search";
import {
  buildSearchParams,
  buildSearchStateParams,
  buildTaxClauseParams,
  createEmptySearchFilters,
  parseSearchFilters,
} from "./url-params";
import { FULL_FILTERS, GOLDEN } from "./search-params.fixture";

describe("buildSearchStateParams", () => {
  it("omits default search state from the public search URL", () => {
    const params = buildSearchStateParams({
      filters: {
        year: [],
        target: [],
        acquirer: [],
        clauseType: [],
        standard_id: [],
        transaction_price_total: [],
        transaction_price_stock: [],
        transaction_price_cash: [],
        transaction_price_assets: [],
        transaction_price_rollover: [],
        transaction_price_buyer_owned: [],
        transaction_consideration: [],
        target_type: [],
        acquirer_type: [],
        target_counsel: [],
        acquirer_counsel: [],
        target_industry: [],
        acquirer_industry: [],
        deal_status: [],
        attitude: [],
        deal_type: [],
        purpose: [],
        target_pe: [],
        acquirer_pe: [],
        page: 1,
        page_size: 25,
      },
      mode: "sections",
      sortBy: "year",
      sortDirection: "desc",
    });

    expect(params.toString()).toBe("");
  });

  it("keeps non-default state shareable", () => {
    const params = buildSearchStateParams({
      filters: {
        year: ["2025"],
        target: [],
        acquirer: [],
        clauseType: [],
        standard_id: [],
        transaction_price_total: [],
        transaction_price_stock: [],
        transaction_price_cash: [],
        transaction_price_assets: [],
        transaction_price_rollover: [],
        transaction_price_buyer_owned: [],
        transaction_consideration: [],
        target_type: [],
        acquirer_type: [],
        target_counsel: [],
        acquirer_counsel: [],
        target_industry: [],
        acquirer_industry: [],
        deal_status: [],
        attitude: [],
        deal_type: [],
        purpose: [],
        target_pe: [],
        acquirer_pe: [],
        page: 2,
        page_size: 50,
      },
      mode: "transactions",
      sortBy: "target",
      sortDirection: "asc",
    });

    expect(params.toString()).toBe(
      "year=2025&page=2&page_size=50&mode=transactions&sort_by=target&sort_direction=asc",
    );
  });
});

describe("search URL format", () => {
  const cases = [
    {
      name: "sections",
      golden: GOLDEN.urlSections,
      state: { mode: "sections", sortBy: "target", sortDirection: "asc" },
    },
    {
      name: "tax",
      golden: GOLDEN.urlTax,
      state: { mode: "tax", sortBy: "year", sortDirection: "desc", taxIncludeRepWarranty: true },
    },
    {
      name: "transactions",
      golden: GOLDEN.urlDeals,
      state: { mode: "transactions", sortBy: "acquirer", sortDirection: "desc" },
    },
  ] as const;

  it.each(cases)("$name: matches the pre-refactor URL byte for byte", ({ golden, state }) => {
    expect(buildSearchStateParams({ filters: FULL_FILTERS, ...state }).toString()).toBe(golden);
  });

  it.each(cases)("$name: a shared link parses and re-serializes to the same URL", ({ golden, state }) => {
    const parsed = parseSearchFilters(new URLSearchParams(golden));
    const rebuilt = buildSearchStateParams({
      filters: parsed,
      ...state,
      taxIncludeRepWarranty: parsed.include_rep_warranty,
    });
    expect(rebuilt.toString()).toBe(golden);
  });

  it("parses every filter field from a shared link", () => {
    const parsed = parseSearchFilters(new URLSearchParams(GOLDEN.urlTax));
    expect(parsed).toEqual({
      ...FULL_FILTERS,
      agreement_uuid: "a-uuid",
      include_rep_warranty: true,
    });
  });

  it("parses an empty URL to empty array filters and no paging", () => {
    const parsed = parseSearchFilters(new URLSearchParams(""));
    const { page: _page, page_size: _pageSize, ...emptyArrays } = createEmptySearchFilters();
    void _page;
    void _pageSize;
    expect(parsed).toEqual(emptyArrays);
  });

  it("reads mode=deals as Deals, with its keyword", () => {
    expect(["deals", "transactions", "tax", "sections", "", null].map(parseSearchMode))
      .toEqual(["transactions", "transactions", "tax", "sections", "sections", "sections"]);
    expect(parseSearchFilters(new URLSearchParams("mode=deals&q=ticking+fee")).text_query).toBe("ticking fee");
  });

  it("ignores blank values, and a year or yes/no value that the API refuses", () => {
    const parsed = parseSearchFilters(new URLSearchParams(
      "year=&year=abc&year=2024&target_pe=yes&target_pe=true&acquirer_pe=yes&target=&acquirer=+&target=Acme&deal_status=&standard_id=",
    ));
    expect(parsed).toMatchObject({
      year: ["2024"], target_pe: ["true"], acquirer_pe: [], target: ["Acme"], acquirer: [], deal_status: [], clauseType: [],
    });
  });

  it.each(["MA.Governing_Law", "Tax.Nav.Reps"])("normalizes %s once without changing party names", (id) => {
    const params = new URLSearchParams({ standard_id: id, target: "Acme Corp." });
    params.append("standard_id", id.toLowerCase());
    const parsed = parseSearchFilters(params);
    expect(parsed.clauseType).toEqual([id.toLowerCase()]);
    expect(parsed.target).toEqual(["Acme Corp."]);
  });

  it.each([true, false, undefined])("preserves the tax representation setting %s in links and requests", (flag) => {
    const filters = { clauseType: ["tax.nav.reps"], include_rep_warranty: flag };
    const state = { filters, sortBy: null, sortDirection: "desc" } as const;
    const link = buildSearchStateParams({ ...state, mode: "tax" });
    const restored = parseSearchFilters(link);
    expect(restored.include_rep_warranty).toBe(flag);
    expect(buildTaxClauseParams(restored).get("include_rep_warranty")).toBe(flag === undefined ? null : String(flag));
    expect(buildSearchStateParams({ ...state, mode: "transactions" }).has("include_rep_warranty")).toBe(false);
  });

  it("buildSearchParams can leave out paging", () => {
    expect(buildSearchParams({ year: ["2020"], page: 2, page_size: 50 }, false).toString()).toBe(
      "year=2020",
    );
  });
});

describe("legacy price buckets", () => {
  it("maps the retired 1B - 5B bucket in old links to the API's two buckets", () => {
    const filters = parseSearchFilters(
      new URLSearchParams("transaction_price_total=1B - 5B&transaction_price_total=2B - 5B"),
    );
    expect(filters.transaction_price_total).toEqual(["1B - 2B", "2B - 5B"]);
  });
});
