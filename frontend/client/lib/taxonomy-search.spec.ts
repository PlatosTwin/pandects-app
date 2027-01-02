import { describe, expect, it } from "vitest";
import { withDescendantIds } from "@/lib/clause-type-index";
import type { ClauseTypeTree } from "@/lib/clause-types";
import {
  buildTaxonomyEntries,
  buildTaxonomySearchEntries,
  filterTaxonomySearchEntries,
  groupTaxonomyResults,
  normalizeForTaxonomySearch,
  taxonomyPattern,
} from "@/lib/taxonomy-search";

describe("taxonomy search", () => {
  const tree: ClauseTypeTree = {
    General: {
      id: "aaa111",
      children: {
        Definitions: {
          id: "bbb222",
          children: {
            "Board Recommendation": {
              id: "f758e6a8d32690bd",
            },
          },
        },
      },
    },
  };

  it("matches taxonomy ids", () => {
    const entries = buildTaxonomySearchEntries(buildTaxonomyEntries(tree));

    expect(filterTaxonomySearchEntries(entries, "f758e6a8d32690bd")).toEqual([
      expect.objectContaining({
        id: "f758e6a8d32690bd",
        l3: "Board Recommendation",
      }),
    ]);
  });

  it("still matches labels", () => {
    const entries = buildTaxonomySearchEntries(buildTaxonomyEntries(tree));

    expect(filterTaxonomySearchEntries(entries, "board")).toEqual([
      expect.objectContaining({
        id: "f758e6a8d32690bd",
        l3: "Board Recommendation",
      }),
    ]);
  });
});

describe("taxonomyPattern", () => {
  it.each([
    ["go shop", "Go-Shop", true],
    ["goshop", "Go-Shop", true],
    ["carve-out", "MAE Carveouts", true],
    ["attorneys’ fees", "Attorneys' Fees", true],
    ["(h)(10)", "Section 338(h)(10) Election", true],
    ["solicit", "Nonsolicitation", true],
    ["third-party cons", "Third Party Consents", true],
    ["top up", "Stop upon Notice", false],
    ["mae", "ma.equity.awards", false],
    ["employees", "Employee Stock Purchase Plan", false],
    ["employee s", "Employee Stock Purchase Plan", true],
    ["real", "Structure Alternative", false],
    ["d&o", "Disclosure Documents", false],
    ["d&o", "D&O Insurance", true],
    [" - ", "Go-Shop", false],
  ])("%s in %s: %s", (query, text, expected) => {
    expect(taxonomyPattern(query)?.test(normalizeForTaxonomySearch(text)) ?? false).toBe(expected);
  });
});

describe("a level 2 entry without children", () => {
  const entries = buildTaxonomyEntries({
    "Tax Interim Operating Covenants": {
      id: "tax.nav.interim",
      children: {
        "Timely Payment of Taxes": { id: "tax.interim.timely_payment", children: {} },
        Other: { id: "tax.nav.interim.other", children: { Leaf: { id: "tax.interim.leaf" } } },
      },
    },
  });

  it("counts as a type, not as a group", () => {
    expect(entries[0]).toMatchObject({ groupCount: 1, typeCount: 2 });
  });

  it("is found by its dotted id", () => {
    const found = filterTaxonomySearchEntries(
      buildTaxonomySearchEntries(entries),
      "tax.interim.timely_payment",
    );
    expect(found.map((entry) => entry.id)).toEqual(["tax.interim.timely_payment"]);
  });
});

describe("withDescendantIds", () => {
  const tree: ClauseTypeTree = {
    A: { id: "a", children: { B: { id: "b", children: { C: { id: "c" } } }, D: { id: "d" } } },
    E: "e",
  };

  it("adds everything below the given ids and keeps unknown ones", () => {
    expect(withDescendantIds(tree, ["b", "gone"]).sort()).toEqual(["b", "c", "gone"]);
    expect(withDescendantIds(tree, ["a"]).sort()).toEqual(["a", "b", "c", "d"]);
    expect(withDescendantIds(tree, [])).toEqual([]);
  });
});

describe("groupTaxonomyResults", () => {
  const tree = buildTaxonomyEntries({
    Termination: {
      id: "termination",
      children: {
        Fees: {
          id: "fees",
          children: {
            "Reverse Fee": { id: "reverse" },
            "Target Fee": { id: "target" },
            Costs: { id: "costs" },
          },
        },
        Notice: { id: "notice" },
      },
    },
    Miscellaneous: { id: "misc" },
  });
  const entries = buildTaxonomySearchEntries(tree);
  it("keeps ancestors once and leaves the original tree intact for export", () => {
    const matches = entries.filter(({ id }) => ["reverse", "target"].includes(id));
    const filtered = groupTaxonomyResults(tree, matches);
    expect(filtered).toMatchObject([{
      id: "termination",
      children: [{ id: "fees", children: [{ id: "reverse" }, { id: "target" }] }],
    }]);
    expect(tree[0].children).toHaveLength(2);
    expect(tree[0].children[0].children).toHaveLength(3);
  });

  it("keeps matching IDs on categories and shallow types even with no matching children", () => {
    const matches = entries.filter(({ id }) => ["notice", "misc"].includes(id));
    expect(groupTaxonomyResults(tree, matches)).toMatchObject([
      { id: "termination", children: [{ id: "notice", children: [] }] },
      { id: "misc", children: [] },
    ]);
  });
});
