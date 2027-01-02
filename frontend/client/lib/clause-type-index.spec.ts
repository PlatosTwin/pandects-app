import { describe, expect, it } from "vitest";
import type { ClauseTypeTree } from "./clause-types";
import { UNLABELED_GROUP_IDS, withoutNodes } from "./clause-type-index";

describe("withoutNodes", () => {
  it("leaves out Tax Matters and keeps the rest of the tree", () => {
    const tree: ClauseTypeTree = {
      "Other Covenants": {
        id: "ma.nav.covenants",
        children: {
          Governance: { id: "ma.nav.covenants.governance", children: { "D&O": { id: "ma.dando" } } },
          "Tax Matters": { id: "ma.nav.covenants.tax" },
        },
      },
      "Governing Law": { id: "ma.governing_law" },
    };
    expect(withoutNodes(tree, UNLABELED_GROUP_IDS)).toEqual({
      "Other Covenants": {
        id: "ma.nav.covenants",
        children: {
          Governance: { id: "ma.nav.covenants.governance", children: { "D&O": { id: "ma.dando" } } },
        },
      },
      "Governing Law": { id: "ma.governing_law" },
    });
  });
});
