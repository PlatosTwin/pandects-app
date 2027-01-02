import type { SearchResult } from "@shared/sections";
import type { TaxClauseSearchResult } from "@shared/tax-clauses";
import type { TransactionSearchResult } from "@shared/transactions";
import { describe, expect, it } from "vitest";
import {
  DEALS_SEARCH_CONFIG,
  SEARCH_CONFIGS,
  buildDealsApiParams,
  buildSectionsApiParams,
  buildTaxClausesApiParams,
} from "./search-configs";
import { FULL_FILTERS, GOLDEN } from "./search-params.fixture";
import { createEmptySearchFilters } from "./url-params";

describe("search API params per mode", () => {
  it("sections: filters, standard_id, paging, metadata fields, sort (unchanged format)", () => {
    expect(
      buildSectionsApiParams({
        filters: FULL_FILTERS,
        sortBy: "target",
        sortDirection: "asc",
      }).toString(),
    ).toBe(GOLDEN.sectionsApi);
  });

  it("tax: clauseType goes out as tax_standard_id, plus include_rep_warranty (unchanged format)", () => {
    expect(
      buildTaxClausesApiParams({
        filters: { ...FULL_FILTERS, include_rep_warranty: true },
        sortBy: "target",
        sortDirection: "asc",
      }).toString(),
    ).toBe(GOLDEN.taxApi);
  });

  it("deals: filters + sort, no metadata (unchanged format)", () => {
    expect(
      buildDealsApiParams({
        filters: FULL_FILTERS,
        sortBy: "target",
        sortDirection: "asc",
      }).toString(),
    ).toBe(GOLDEN.dealsApi);
  });

  it("omits sort when sortBy is null and ignores include_rep_warranty outside tax", () => {
    const snapshot = {
      filters: { ...createEmptySearchFilters(), include_rep_warranty: true },
      sortBy: null,
      sortDirection: "desc" as const,
    };
    expect(buildDealsApiParams(snapshot).toString()).toBe("page=1&page_size=25");
    expect(buildSectionsApiParams(snapshot).get("include_rep_warranty")).toBeNull();
    expect(buildTaxClausesApiParams(snapshot).get("include_rep_warranty")).toBe("true");
  });

  it("each config's builder round-trips through its own query string", () => {
    for (const config of Object.values(SEARCH_CONFIGS)) {
      const params = config.buildApiParams({
        filters: FULL_FILTERS,
        sortBy: "year",
        sortDirection: "desc",
      });
      expect(new URLSearchParams(params.toString()).toString()).toBe(params.toString());
    }
  });

  it("uses v1 paths as api_error endpoint labels", () => {
    for (const config of Object.values(SEARCH_CONFIGS)) {
      expect(config.telemetry.endpointLabel).toBe(config.endpoint);
    }
  });
});

describe("Search CSV", () => {
  it("protects formula-like filing text in every search mode", () => {
    const section = SEARCH_CONFIGS.sections.csv.toRow({ section_title: "=1" } as SearchResult);
    const tax = SEARCH_CONFIGS.tax.csv.toRow({
      tax_standard_ids: ["tax.returns"],
      clause_text: " +2",
    } as TaxClauseSearchResult);
    const deal = SEARCH_CONFIGS.transactions.csv.toRow({ target: "@name" } as TransactionSearchResult);
    expect(section.split(",")[4]).toBe(`"'=1"`);
    expect(tax.split(",")[5]).toBe(`"' +2"`);
    expect(deal.split(",")[1]).toBe(`"'@name"`);
  });

  it("exports the section text a reader sees, not its XML", () => {
    const row = SEARCH_CONFIGS.sections.csv.toRow({
      xml: '<text>(a) The “Fee” &amp; costs.</text><page>87</page><pageUUID>17b9709c-ff12</pageUUID><text>(b) No &quot;waiver&quot;.</text>',
      section_uuid: "s", agreement_uuid: "a",
    } as SearchResult);
    expect(row).toBe(',,,,,"(a) The “Fee” & costs.\n(b) No ""waiver"".",s,a,,,,,,');
  });

  it("adds the deal fields after the existing section columns and leaves unknown values empty", () => {
    const { headers, toRow } = SEARCH_CONFIGS.sections.csv;
    expect(headers).toEqual([
      "Year", "Target", "Acquirer", "Article Title", "Section Title", "Text", "Section UUID", "Agreement UUID",
      "Deal Type", "Deal Status", "Purpose", "Deal Value", "Filed", "SEC Filing URL",
    ]);
    const cells = (section: Partial<SearchResult>) => toRow({ xml: "", ...section } as SearchResult).split(",");
    expect(cells({
      metadata: {
        deal_type: "tender_offer", deal_status: "complete", purpose: "strategic",
        transaction_price_total: 1000000.75, filing_date: "2026-12-11", url: "=HYPERLINK(0)",
      },
    }).slice(8)).toEqual([
      '"Tender Offer"', '"Complete"', '"Strategic"', "1000000.75", '"2026-12-11"', `"'=HYPERLINK(0)"`,
    ]);
    for (const metadata of [undefined, { deal_type: null, transaction_price_total: null, url: null }]) {
      const row = cells({ metadata });
      expect(row).toHaveLength(headers.length);
      expect(row.slice(8)).toEqual(["", "", "", "", "", ""]);
    }
  });

  it("adds industry names after the existing deal columns and leaves unknown values empty", () => {
    const { headers, toRow } = DEALS_SEARCH_CONFIG.csv;
    const cells = (deal: Partial<TransactionSearchResult>) =>
      Object.fromEntries(toRow(deal as TransactionSearchResult).split(",").map((cell, i) => [headers[i], cell]));
    expect(headers.slice(-3)).toEqual(["Agreement UUID", "Target Industry Name", "Acquirer Industry Name"]);
    expect(cells({
      deal_type: "tender_offer", deal_status: "complete", target_industry: "5112", target_industry_label: "Software Publishers",
      acquirer_industry: "33", acquirer_industry_label: "Manufacturing",
    })).toMatchObject({
      "Deal Type": '"Tender Offer"', "Deal Status": '"Complete"',
      "Target Industry": '"5112"', "Target Industry Name": '"Software Publishers"',
      "Acquirer Industry": '"33"', "Acquirer Industry Name": '"Manufacturing"',
    });
    const unknown = cells({
      deal_type: null, deal_status: null, attitude: null, purpose: null, transaction_consideration: null,
      target_industry: null, target_industry_label: null, agreement_uuid: "a",
    });
    expect(Object.entries(unknown).filter(([, cell]) => cell)).toEqual([["Agreement UUID", "a"]]);
  });

  it.each([123456789, 123123456, 1000000.75, -42.5, 0, null])("keeps the raw price %s and ISO dates", (amount) => {
    const row = DEALS_SEARCH_CONFIG.csv.toRow({
      transaction_price_total: amount,
      filing_date: "2026-12-11",
      announce_date: null,
      close_date: "2026-12-27",
    } as TransactionSearchResult);
    expect(row.split(",").slice(8, 12)).toEqual([
      amount == null ? "" : String(amount), '"2026-12-11"', "", '"2026-12-27"',
    ]);
  });
});
