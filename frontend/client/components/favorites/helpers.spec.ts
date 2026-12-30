import { describe, expect, it } from "vitest";

import {
  contextLabels,
  favoriteHref,
  filterFavorites,
  isFilter,
} from "@/components/favorites/helpers";
import { EMPTY_FILTERS, type AgreementMetadata } from "@/components/favorites/types";
import { parseAgreementOrigin } from "@/lib/agreement-links";
import type { Favorite } from "@/lib/favorites-api";

const base = { id: "f-1", agreement_uuid: "agr-1" } as Favorite;

describe("favoriteHref", () => {
  it("links a section favorite to its section, with Favorites as the origin", () => {
    const href = favoriteHref({ ...base, item_type: "section", item_uuid: "sec-1" });
    const url = new URL(href ?? "", "http://x");
    expect(url.pathname).toBe("/agreements/agr-1");
    expect(url.searchParams.get("focusSectionUuid")).toBe("sec-1");
    expect(parseAgreementOrigin(url.searchParams.get("from"))?.label).toBe("Back to Favorites");
  });

  it("links an agreement favorite without a focus section", () => {
    const href = favoriteHref({ ...base, item_type: "agreement", item_uuid: "agr-1" });
    expect(href).toBe("/agreements/agr-1?from=%2Ffavorites");
  });

  it("opens an excerpt without a section at the agreement, keeping its text out of the URL", () => {
    const href = favoriteHref({
      ...base,
      item_type: "excerpt",
      item_uuid: "excerpt-1",
      context: { agreement_uuid: "agr-1", quote: "Saved words" },
    });
    expect(href).toBe("/agreements/agr-1?from=%2Ffavorites#excerpt=f-1");
  });

  it("returns null without an agreement", () => {
    expect(
      favoriteHref({ ...base, agreement_uuid: null, item_type: "section", item_uuid: "s" } as Favorite),
    ).toBeNull();
  });
});

describe("contextLabels", () => {
  it("returns the string labels saved in the favorite's context", () => {
    const fav = {
      ...base,
      context: { standard_id_labels: { "802": "Definitions", "803": 7, "804": " " } },
    } as Favorite;
    expect(contextLabels(fav, "standard_id_labels")).toEqual({ "802": "Definitions" });
  });

  it("returns an empty map when the context has no label map", () => {
    expect(contextLabels({ ...base, context: null } as Favorite, "standard_id_labels")).toEqual({});
    expect(
      contextLabels({ ...base, context: { standard_id_labels: ["802"] } } as Favorite, "standard_id_labels"),
    ).toEqual({});
  });
});

function fav(overrides: Partial<Favorite>): Favorite {
  return {
    id: "f",
    project_id: "p-default",
    project_ids: ["p-default"],
    item_type: "section",
    item_uuid: "item",
    note: null,
    context: null,
    created_at: null,
    updated_at: null,
    agreement_uuid: null,
    tags: [],
    ...overrides,
  };
}

const AGREEMENTS: Record<string, AgreementMetadata | null> = {
  big: {
    agreement_uuid: "big",
    year: 2021,
    target: "Acme Corp",
    acquirer: "Globex",
    transaction_price_total: 5_000_000_000,
  },
  small: {
    agreement_uuid: "small",
    year: 2015,
    target: "Initech",
    acquirer: "Hooli",
    transaction_price_total: 50_000_000,
  },
};

const ROWS = [
  fav({ id: "a", agreement_uuid: "big", project_ids: ["p1", "p2"], tags: [{ id: "t1", name: "hot", color: "red" }] }),
  fav({ id: "b", agreement_uuid: "small", item_type: "agreement", project_id: "p1", project_ids: [] }),
  fav({ id: "c", item_type: "tax_clause", context: { target: "Context Target Inc" } }),
];

function ids(
  options: Omit<Partial<Parameters<typeof filterFavorites>[1]>, "filters"> & {
    filters?: Partial<typeof EMPTY_FILTERS>;
  },
) {
  return filterFavorites(ROWS, {
    activeProjectId: options.activeProjectId ?? null,
    filter: options.filter ?? "all",
    filters: { ...EMPTY_FILTERS, ...options.filters },
    agreementByUuid: options.agreementByUuid ?? AGREEMENTS,
  }).map((row) => row.id);
}

describe("filterFavorites", () => {
  it("keeps everything with no filters", () => {
    expect(ids({})).toEqual(["a", "b", "c"]);
  });

  it("matches a project through project_ids or the primary project_id", () => {
    expect(ids({ activeProjectId: "p1" })).toEqual(["a", "b"]);
    expect(ids({ activeProjectId: "p2" })).toEqual(["a"]);
  });

  it("filters by item type and requires every selected tag", () => {
    expect(ids({ filter: "agreement" })).toEqual(["b"]);
    expect(ids({ filters: { tagIds: ["t1"] } })).toEqual(["a"]);
    expect(ids({ filters: { tagIds: ["t1", "t2"] } })).toEqual([]);
  });

  it("matches target and acquirer text from metadata, then from the saved context", () => {
    expect(ids({ filters: { target: "  ACME " } })).toEqual(["a"]);
    expect(ids({ filters: { acquirer: "hoo" } })).toEqual(["b"]);
    expect(ids({ filters: { target: "context target" } })).toEqual(["c"]);
  });

  it("matches a printed party name however it is typed", () => {
    const agreementByUuid = {
      big: { ...AGREEMENTS.big!, target: "Moody’s\u00a0 Analytics", acquirer: "Nestlé Holdings–US" },
    };
    expect(ids({ filters: { target: "moody's analytics" }, agreementByUuid })).toEqual(["a"]);
    expect(ids({ filters: { target: "Moody’s analytics" }, agreementByUuid })).toEqual(["a"]);
    expect(ids({ filters: { acquirer: "nestle  holdings-us" }, agreementByUuid })).toEqual(["a"]);
  });

  it("filters by year and size, leaving out favorites without metadata", () => {
    expect(ids({ filters: { yearMin: "2020" } })).toEqual(["a"]);
    expect(ids({ filters: { yearMax: "2016" } })).toEqual(["b"]);
    expect(ids({ filters: { sizeMinUsd: "100000000" } })).toEqual(["a"]);
    expect(ids({ filters: { sizeMaxUsd: "100000000" } })).toEqual(["b"]);
    expect(ids({ filters: { yearMin: "2000" }, agreementByUuid: {} })).toEqual([]);
  });
});

describe("isFilter", () => {
  it("accepts the tab values only", () => {
    for (const value of ["all", "section", "excerpt", "agreement", "tax_clause"]) {
      expect(isFilter(value)).toBe(true);
    }
    expect(isFilter("deal")).toBe(false);
    expect(isFilter("")).toBe(false);
  });
});
