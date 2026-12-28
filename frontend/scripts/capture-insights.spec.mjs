import { describe, expect, it } from "vitest";
import index from "../client/data/agreement-index.json" with { type: "json" };
import trends from "../client/data/ownership.json" with { type: "json" };
import leaders from "../client/data/leaderboards.json" with { type: "json" };
import { capture } from "./capture-insights.mjs";
import { releaseDefines } from "./published-release.ts";

const [release] = JSON.parse(releaseDefines.__PUBLISHED_RELEASE__).releases;

function side({ top_by_count, years }) {
  return {
    top_by_count: top_by_count.map(row => ({ ...row, years: [] })),
    top_by_value: [],
    annual: years.map(year => ({ year })),
  };
}

function api({ stale, dealTypes = index.dealTypes, published = release } = {}) {
  const responses = {
    "changelog.json": { releases: [published] },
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
  it("ships every filing year with only the processed agreements counted", () => {
    const { filingYears, count } = JSON.parse(releaseDefines.__PUBLISHED_RELEASE__);
    const years = [...new Set(index.status.years.map(row => row.year))].sort((a, b) => a - b);
    expect(filingYears).toEqual(years.map(year => [year,
      index.dealTypes.years.filter(row => row.year === year).reduce((sum, row) => sum + row.count, 0),
    ]));
    expect(filingYears.reduce((sum, [, n]) => sum + n, 0)).toBe(count);
  });

  it("reconciles all three pages and excludes the other tabs and chart series", async () => {
    expect(await capture(api())).toEqual({ "agreement-index": index, ownership: trends, leaderboards: leaders });
  });

  it("rejects a single stale response", async () => {
    await expect(capture(api({ stale: "agreement-trends" }))).rejects.toThrow("Wrong release");
  });

  it("rejects public metadata from a different upload, even with matching counts", async () => {
    await expect(capture(api({ published: { ...release, dump_key: "dumps/other.sql.gz" } })))
      .rejects.toThrow("Wrong dump in public changelog");
    await expect(capture(api({ published: { ...release, dump_sha256: "0".repeat(64) } })))
      .rejects.toThrow("Wrong release in public changelog");
  });

  it("catches misdated rows even when the headline total still matches", async () => {
    const dealTypes = structuredClone(index.dealTypes);
    dealTypes.years[0].year += 1;
    await expect(capture(api({ dealTypes }))).rejects.toThrow("Inconsistent totals");
  });
});
