import { describe, expect, it } from "vitest";
import { withDescendantIds } from "@/lib/clause-type-index";
import type { ClauseTypeTree } from "@/lib/clause-types";
import {
  buildTaxonomyEntries,
  buildTaxonomySearchEntries,
  filterTaxonomySearchEntries,
  sortTaxonomyResults,
  type TaxonomySearchEntry,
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

describe("sortTaxonomyResults", () => {
  const entry = (l1: string, l2?: string, l3?: string) =>
    ({ id: [l1, l2, l3].filter(Boolean).join("/"), l1, l2, l3 }) as TaxonomySearchEntry;

  it("orders by depth, then by each path level ignoring case, without mutating", () => {
    const results = [
      entry("b", "x", "leaf"),
      entry("B"),
      entry("a", "Y"),
      entry("a"),
      entry("a", "x", "Z"),
      entry("a", "x", "y"),
      entry("a", "x"),
    ];
    const before = results.map((result) => result.id);
    expect(sortTaxonomyResults(results).map((result) => result.id)).toEqual([
      "a",
      "B",
      "a/x",
      "a/Y",
      "a/x/y",
      "a/x/Z",
      "b/x/leaf",
    ]);
    expect(results.map((result) => result.id)).toEqual(before);
  });
});
