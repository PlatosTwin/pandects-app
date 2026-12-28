import { describe, expect, it } from "vitest";
import index from "../client/data/agreement-index.json" with { type: "json" };
import trends from "../client/data/ownership.json" with { type: "json" };
import leaders from "../client/data/leaderboards.json" with { type: "json" };
import { capture } from "./capture-insights.mjs";

function side({ top_by_count, years }) {
  return {
    top_by_count: top_by_count.map(row => ({ ...row, years: [] })),
    top_by_value: [],
    annual: years.map(year => ({ year })),
  };
}

function api({ stale, dealTypes = index.dealTypes } = {}) {
  const responses = {
    "agreements-summary": index.summary,
    "agreements-status-summary": index.status,
    "agreements-deal-types-summary": dealTypes,
    "agreement-trends": { ownership: trends.ownership, industries: {} },
    "counsel-leaderboards": { buy_side: side(leaders.buy_side), sell_side: side(leaders.sell_side) },
  };
  return async url => {
    const endpoint = url.split("/").at(-1);
    return Response.json(responses[endpoint], {
      headers: { "X-Pandects-Dump-Hash": endpoint === stale ? "older" : index.sha256 },
    });
  };
}

describe("release figures", () => {
  it("reconciles all three pages and excludes the other tabs and chart series", async () => {
    expect(await capture(api())).toEqual({ "agreement-index": index, ownership: trends, leaderboards: leaders });
  });

  it("rejects a single stale response", async () => {
    await expect(capture(api({ stale: "agreement-trends" }))).rejects.toThrow("Wrong release");
  });

  it("catches misdated rows even when the headline total still matches", async () => {
    const dealTypes = structuredClone(index.dealTypes);
    dealTypes.years[0].year += 1;
    await expect(capture(api({ dealTypes }))).rejects.toThrow("Inconsistent totals");
  });
});
