// @vitest-environment jsdom
import { useActiveChips } from "./SearchActiveFilters";
import { afterEach, describe, expect, it } from "vitest";
import type { SearchResult } from "@shared/sections";
import { buildTaxClauseParams, createEmptySearchFilters, parseSearchFilters } from "@/lib/url-params";
import { buildStarterQueries } from "./SearchEmptyState";
import { keywordHighlightPattern } from "./Highlight";
import { sourceMatches } from "@/lib/normalized-matches";
import { validateKeywordQuery } from "./keyword-query";
import { savedSpans } from "./saved-passages";
import { previewStart } from "./ResultBits";
import {
  FACET_GROUP_FIELDS,
  bucketsBetween,
  clearUnscopedSearches,
  cleanSnippet,
  collapseTaxonomyPath,
  countActiveFilters,
  countRailFilters,
  describeSearch,
  filtersForModeSwitch,
  formatBucketRange,
  groupSectionResults,
  hasAnySearchFilter,
  loadRecentSearches,
  resetFieldsPatch,
  saveRecentSearch,
  summarizeYearRange,
  yearsBetween,
} from "./search-ui";

function section(overrides: Partial<SearchResult>): SearchResult {
  return {
    id: overrides.section_uuid ?? "s",
    year: 2023,
    target: "Target Co",
    acquirer: "Acquirer Co",
    article_title: "Article VII",
    section_title: "Section 7.1 Efforts",
    standard_id: [],
    standard_id_labels: {},
    xml: "<text>Body text.</text>",
    section_uuid: "s",
    agreement_uuid: "a",
    verified: false,
    ...overrides,
  };
}

describe("facet group counts and reset", () => {
  const filters = {
    ...createEmptySearchFilters(),
    year: ["2021", "2022", "2023"],
    transaction_price_total: ["100M - 250M", "250M - 500M"],
    deal_status: ["pending", "complete"],
    target: ["Acme"],
    target_counsel: ["Firm A"],
    agreement_uuid: "abc",
    clauseType: ["x"],
  };

  it("counts a range once and list values one by one", () => {
    // year range (1) + value range (1) + two statuses (2)
    expect(countActiveFilters(filters, FACET_GROUP_FIELDS.deal)).toBe(4);
    expect(countActiveFilters(filters, FACET_GROUP_FIELDS.parties)).toBe(1);
    expect(countActiveFilters(filters, FACET_GROUP_FIELDS.counsel)).toBe(1);
    expect(countActiveFilters(filters, FACET_GROUP_FIELDS.advanced)).toBe(1);
  });

  it("totals the rail (the query-bar clause type is not a rail filter)", () => {
    expect(countRailFilters(filters, "sections")).toBe(7);
    expect(countRailFilters({ ...filters, include_rep_warranty: true }, "tax")).toBe(8);
    expect(countRailFilters({ ...filters, include_rep_warranty: true }, "sections")).toBe(7);
  });

  it("resets only the group's own fields", () => {
    const next = { ...filters, ...resetFieldsPatch(FACET_GROUP_FIELDS.deal) };
    expect(countActiveFilters(next, FACET_GROUP_FIELDS.deal)).toBe(0);
    expect(next.target).toEqual(["Acme"]);
    expect(next.agreement_uuid).toBe("abc");
    const advanced = { ...filters, ...resetFieldsPatch(FACET_GROUP_FIELDS.advanced) };
    expect(advanced.agreement_uuid).toBeUndefined();
    expect(advanced.deal_status).toEqual(["pending", "complete"]);
  });

  it("counts an explicit tax exclusion and lets the user reset it to the automatic default", () => {
    const excluded = { include_rep_warranty: false };
    expect(hasAnySearchFilter(excluded, "tax")).toBe(true);
    expect(countRailFilters(excluded, "tax")).toBe(1);
    expect(countRailFilters(excluded, "sections")).toBe(0);
    const chips = useActiveChips(excluded, "tax", {});
    expect(chips).toMatchObject([{ label: "Excludes", value: "Reps & warranties" }]);
    expect(hasAnySearchFilter({ ...excluded, ...chips[0].remove }, "tax")).toBe(false);
    expect(useActiveChips(excluded, "sections", {})).toEqual([]);
  });

  it("knows when anything narrows the search", () => {
    expect(hasAnySearchFilter(createEmptySearchFilters(), "sections")).toBe(false);
    expect(hasAnySearchFilter({ ...createEmptySearchFilters(), text_query: "fee" }, "sections")).toBe(true);
    expect(hasAnySearchFilter({ ...createEmptySearchFilters(), clauseType: ["x"] }, "tax")).toBe(true);
  });

  it("ignores the keyword in modes without keyword search", () => {
    const keywordOnly = { ...createEmptySearchFilters(), text_query: "indemnification" };
    expect(hasAnySearchFilter(keywordOnly, "tax")).toBe(false);
    expect(hasAnySearchFilter(keywordOnly, "transactions")).toBe(true);
    expect(describeSearch("transactions", createEmptySearchFilters(), {})).toBe("All deals");
    expect(describeSearch("tax", keywordOnly, {})).toBe("Tax · No filters");
    expect(useActiveChips(keywordOnly, "tax", {})).toEqual([]);
    expect(useActiveChips(keywordOnly, "sections", {}).map((chip) => chip.key)).toEqual(["q"]);
  });

  it("drops the clause type only when crossing into or out of Tax", () => {
    expect(filtersForModeSwitch(filters, "sections", "transactions").clauseType).toEqual(["x"]);
    expect(filtersForModeSwitch(filters, "sections", "tax").clauseType).toEqual([]);
    expect(filtersForModeSwitch(filters, "tax", "transactions").clauseType).toEqual([]);
  });
});

describe("ranges", () => {
  it("expands and summarizes year ranges", () => {
    expect(yearsBetween("2023", "2021")).toEqual(["2023", "2022", "2021"]);
    expect(summarizeYearRange(["2021", "2023", "2022"])).toEqual({ from: "2021", to: "2023", contiguous: true });
    expect(summarizeYearRange(["2019", "2021"]).contiguous).toBe(false);
  });

  it("maps a value range onto the API's buckets", () => {
    expect(bucketsBetween("100M - 250M", "500M - 750M")).toEqual(["100M - 250M", "250M - 500M", "500M - 750M"]);
  });

  it("states that a value range leaves out its upper limit", () => {
    // The API's buckets hold their lower limit and stop just before the upper one.
    expect(formatBucketRange("100M - 250M", "750M - 1B")).toBe("$100M to under $1B");
    expect(formatBucketRange("1B - 2B", "2B - 5B")).toBe("$1B to under $5B");
    expect(formatBucketRange("0 - 100M", "0 - 100M")).toBe("$0 to under $100M");
    expect(formatBucketRange("5B - 10B", "20B+")).toBe("$5B+");
  });
});

describe("section text and grouping", () => {
  it("collapses repeated taxonomy segments", () => {
    expect(collapseTaxonomyPath(["Other / Unclassified", "Other / Unclassified", "Other / Unclassified"])).toEqual([
      "Other / Unclassified",
    ]);
    expect(collapseTaxonomyPath(["Termination", "Termination Fee"])).toEqual(["Termination", "Termination Fee"]);
  });

  it("groups hits by the first occurrence of each deal and hides empty sections", () => {
    const groups = groupSectionResults(
      [
        section({ section_uuid: "1", agreement_uuid: "A" }),
        section({ section_uuid: "2", agreement_uuid: "A" }),
        section({ section_uuid: "3", agreement_uuid: "A", xml: "" }),
        section({ section_uuid: "4", agreement_uuid: "B", xml: "<text>[Intentionally Omitted]</text>" }),
        section({ section_uuid: "5", agreement_uuid: "A" }),
      ],
      11,
    );
    expect(groups.map((g) => g.agreementUuid)).toEqual(["A", "B"]);
    expect(groups[0].lead?.result.section_uuid).toBe("1");
    expect(groups[0].lead?.position).toBe(11);
    expect(groups[0].more.map((i) => i.result.section_uuid)).toEqual(["2", "5"]);
    expect(groups[0].empty.map((i) => i.result.section_uuid)).toEqual(["3"]);
    // A run of only empty sections has no lead card.
    expect(groups[1].lead).toBeNull();
    expect(groups[1].empty).toHaveLength(1);
    expect(groups[0].more[1].position).toBe(15);
  });

  it("treats redacted sections as gated, not empty", () => {
    const [group] = groupSectionResults([
      section({ xml: '<text redacted="true">[REDACTED]</text>' }),
    ]);
    expect(group.lead?.redacted).toBe(true);
    expect(group.empty).toHaveLength(0);
  });

  it("removes page markers that leak into API snippets", () => {
    expect(cleanSnippet("...failure. 77 908fdb16-cc24-11f1-9296-be44a5e954c7 (c) Reverse Fee...")).toBe(
      "...failure. (c) Reverse Fee...",
    );
  });
});

describe("saved passage offsets", () => {
  const point = (offset: number, key = "s/1") => ({ kind: "paragraph", key, offset });
  const passage = (quote: string, start = point(10), end = point(13)) => ({
    context: { quote, location: { region: "body", start, end } },
  });

  it("places a bookmark on the third repeated word in the saved paragraph", () => {
    const item = groupSectionResults([section({
      xml: "<text>the the the the</text><text>the   the the the</text>",
    })])[0].lead!;
    expect(savedSpans(item, [passage("the")])).toEqual([{ start: 24, end: 27 }]);
    expect(savedSpans(item, [passage("the", point(11), point(14))])).toEqual([]);
    expect(savedSpans(item, [passage("the", point(0, "s/9"), point(3, "s/9"))])).toEqual([]);
  });

  it("decodes entities and validates both ends of a multi-paragraph quote", () => {
    const item = groupSectionResults([section({
      xml: "<text>A &amp; B</text><text>Buyer pays</text>",
    })])[0].lead!;
    const fav = passage("& B Buyer", point(2, "s/0"), point(5));
    expect(savedSpans(item, [fav])).toEqual([{ start: 2, end: 11 }]);
    expect(savedSpans({ ...item, redacted: true }, [fav])).toEqual([]);
    expect(savedSpans({ ...item, text: "Changed" }, [fav])).toEqual([]);
  });
});

describe("keyword helpers", () => {
  it("requires an indexed part within each apostrophe term outside exact phrases", () => {
    for (const mode of ["all_terms", "any_terms"] as const) {
      expect(validateKeywordQuery("borrower’s consent", mode)).toBeNull();
      expect(validateKeywordQuery("O'Brien", mode)).toBeNull();
      expect(validateKeywordQuery("it's due", mode)).toMatch(/Exact phrase/);
      expect(validateKeywordQuery("it’s", mode)).toMatch(/Exact phrase/);
    }
    expect(validateKeywordQuery("it's due", "phrase")).toBeNull();
    expect(validateKeywordQuery("it's", "phrase")).toMatch(/longer word/);
  });

  it("reads every kind of apostrophe the same way", () => {
    for (const mark of "'‘’‛′ʼ") {
      expect(validateKeywordQuery(`it${mark}s`, "all_terms")).toMatch(/Exact phrase/);
      const pattern = keywordHighlightPattern(`arm${mark}s length`)!;
      for (const printed of ["arm’s-length", "arm's length"]) {
        expect([...sourceMatches(`at ${printed} terms`, pattern)].map((match) => match[0])).toEqual([printed]);
      }
    }
  });

  it("mirrors the API's keyword rules", () => {
    expect(validateKeywordQuery("reverse termination fee", "phrase")).toBeNull();
    expect(validateKeywordQuery("the", "phrase")).toMatch(/short, common words/);
    expect(validateKeywordQuery("fee of the", "all_terms")).toMatch(/Exact phrase/);
    expect(validateKeywordQuery("in*", "phrase")).toMatch(/3 letters/);
    expect(validateKeywordQuery("a*b", "phrase")).toMatch(/end of a word/);
    expect(validateKeywordQuery("indemnif*", "any_terms")).toBeNull();
    expect(validateKeywordQuery("one two three four five six seven eight nine", "any_terms")).toMatch(/at most 8/);
    // The API drops accents first: "thé" is the common word "the", and "œu" has three letters.
    expect(validateKeywordQuery("thé vert", "all_terms")).toMatch(/Exact phrase/);
    expect(validateKeywordQuery("œu*", "phrase")).toBeNull();
  });

  it("rejects a prefix that covers a common word when no other word carries the search", () => {
    expect(validateKeywordQuery("wit* prejudice", "phrase")).toBeNull();
    expect(validateKeywordQuery("wit* prejudice", "all_terms")).toBeNull();
    expect(validateKeywordQuery("without*", "phrase")).toBeNull();
    expect(validateKeywordQuery("wit* prejudice", "any_terms")).toMatch(/common word “with”/);
    expect(validateKeywordQuery("wit*", "phrase")).toMatch(/common word “with”/);
    expect(validateKeywordQuery("the wit* prejudice", "all_terms")).toMatch(/Exact phrase/);
  });

  it("highlights a phrase across punctuation and word prefixes", () => {
    const phrase = keywordHighlightPattern("material adverse effect", "phrase");
    expect("a Material Adverse-Effect clause".match(phrase!)?.[0]).toBe("Material Adverse-Effect");
    const prefix = keywordHighlightPattern("indemnif*", "any_terms");
    expect("the Indemnification provisions".match(prefix!)?.[0]).toBe("Indemnification");
  });

  it("starts a collapsed preview at the first match when it sits deep in the text", () => {
    const text = `${"Intro words. ".repeat(40)}\n(c) Reverse Termination Fee applies.`;
    const start = previewStart(text, keywordHighlightPattern("reverse termination fee"));
    expect(text.slice(start)).toBe("(c) Reverse Termination Fee applies.");
    expect(previewStart("Reverse termination fee up top.", keywordHighlightPattern("reverse termination fee"))).toBe(0);
  });
});

describe("taxonomy lookups", () => {
  it("links tax starters to the named group or provision even when a child shares its label", () => {
    const tax = {
      "Transfer Taxes": {
        id: "tax.nav.transfer_withholding.transfer",
        children: {
          "Transfer Tax Allocation": "tax.transfer.allocation",
          "Transfer Tax Return Filing Responsibility": "tax.transfer.return_filing",
        },
      },
      "Purchase Price Allocation": {
        id: "tax.nav.deal.allocation",
        children: {
          "Purchase Price Allocation": "tax.allocation.purchase_price",
          "Purchase Price Allocation Methodology / Schedule": "tax.allocation.methodology",
        },
      },
      "Straddle Period Allocation Rules": { id: "tax.nav.indemnity.straddle" },
      "Section 338 / 336 / Similar Elections": "tax.election.338h10",
      "Tax Indemnity Obligation": "tax.indemnity.obligation",
    };
    const starters = buildStarterQueries("tax", {}, tax);
    const queries = starters.map(({ label, href }) => {
      const params = new URL(href, "https://pandects.org").searchParams;
      expect(params.get("mode")).toBe("tax");
      return [label, ...buildTaxClauseParams(parseSearchFilters(params)).getAll("tax_standard_id")];
    });
    expect(queries).toEqual([
      ["Sections 338, 336, and similar elections", "tax.election.338h10"],
      ["Purchase price allocation", "tax.nav.deal.allocation"],
      ["Tax indemnity obligation", "tax.indemnity.obligation"],
      ["Straddle period allocation", "tax.nav.indemnity.straddle"],
      ["Transfer taxes", "tax.nav.transfer_withholding.transfer"],
    ]);
    expect(buildStarterQueries("tax", {}, tax["Transfer Taxes"].children)).toEqual([]);
  });

  it("keeps section shortcuts tied to their IDs even when similar labels come first", () => {
    const tree = {
      "Termination Fee as Exclusive Remedy": "ma.termination.fee.exclusive_remedy",
      "Target Termination Fee": "ma.termination.fee.target",
    };
    const fees = buildStarterQueries("sections", tree, {}).filter(({ key }) => key === "termination-fee");
    expect(fees).toHaveLength(1);
    const params = new URL(fees[0].href, "https://pandects.org").searchParams;
    expect(parseSearchFilters(params).clauseType).toEqual(["ma.termination.fee.target"]);
  });

  it("labels a search without raw ids", () => {
    const label = describeSearch(
      "sections",
      { ...createEmptySearchFilters(), text_query: "fee", clauseType: ["fee", "zzz"], deal_status: ["pending"] },
      { fee: "Termination Fee" },
    );
    expect(label).toBe("Sections · “fee” · Termination Fee +1 · 1 filter");
  });
});

describe("recent searches", () => {
  afterEach(() => {
    localStorage.clear();
    sessionStorage.clear();
  });

  it("drops both shared histories and keeps each account and guest separate within this tab", () => {
    const entry = { search: "q=fee", label: "Fee", mode: "sections" } as const;
    for (const version of ["v1", "v2"]) {
      localStorage.setItem(`pandects.recentSearches.${version}`, JSON.stringify([entry]));
    }
    expect(loadRecentSearches(null)).toEqual([]);
    expect(loadRecentSearches("member")).toEqual([]);
    clearUnscopedSearches();
    saveRecentSearch("member", entry);
    saveRecentSearch(null, { ...entry, search: "q=guest" });
    expect(loadRecentSearches("member")).toEqual([entry]);
    expect(loadRecentSearches(null).map(item => item.search)).toEqual(["q=guest"]);
    expect(loadRecentSearches("guest")).toEqual([]);
    expect(localStorage.length).toBe(0);
    sessionStorage.clear();
    expect(loadRecentSearches("member")).toEqual([]);
    expect(loadRecentSearches(null)).toEqual([]);
  });

  it("strips hidden keywords from old and new Tax links before deduplicating", () => {
    const entry = { mode: "tax", label: "Tax", search: "mode=tax&include_rep_warranty=false" } as const;
    const stale = { ...entry, search: entry.search + "&q=private&match=all_terms" };
    sessionStorage.setItem("pandects.recentSearches.guest", JSON.stringify([stale]));
    expect(loadRecentSearches(null)).toEqual([entry]);
    expect(saveRecentSearch(null, stale)).toEqual([entry]);
    expect(sessionStorage.getItem("pandects.recentSearches.guest")).not.toContain("private");
  });

  it("keeps the newest five, deduplicated, and survives bad storage", () => {
    for (let i = 0; i < 7; i += 1) {
      saveRecentSearch("u1", { search: `q=${i}`, label: `#${i}`, mode: "sections" });
    }
    saveRecentSearch("u1", { search: "q=3", label: "#3 again", mode: "sections" });
    const list = loadRecentSearches("u1");
    expect(list.map((entry) => entry.search)).toEqual(["q=3", "q=6", "q=5", "q=4", "q=2"]);
    sessionStorage.setItem(sessionStorage.key(0)!, "{not json");
    expect(loadRecentSearches("u1")).toEqual([]);
  });

  it("replaces the newest entry while a search is being refined", () => {
    saveRecentSearch(null, { search: "a", label: "A", mode: "sections" });
    saveRecentSearch(null, { search: "b", label: "B", mode: "sections" });
    saveRecentSearch(null, { search: "b2", label: "B2", mode: "sections" }, { replaceNewest: true });
    expect(loadRecentSearches(null).map((entry) => entry.search)).toEqual(["b2", "a"]);
  });
});
