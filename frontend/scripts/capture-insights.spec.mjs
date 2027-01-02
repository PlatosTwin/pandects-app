import { readFileSync } from "node:fs";
import { describe, expect, it } from "vitest";
import { parse } from "yaml";
import index from "../client/data/agreement-index.json" with { type: "json" };
import trends from "../client/data/ownership.json" with { type: "json" };
import leaders from "../client/data/leaderboards.json" with { type: "json" };
import taxonomy from "../client/data/taxonomy.json" with { type: "json" };
import { capture } from "./capture-insights.mjs";
import { releaseDefines } from "./published-release.ts";

const [release] = parse(readFileSync(new URL("../../bulk/changelog/changelog.yml", import.meta.url), "utf8")).releases;

function side({ top_by_count, years }) {
  return {
    top_by_count: top_by_count.map(row => ({ ...row, years: [] })),
    top_by_value: [],
    annual: years.map(year => ({ year })),
  };
}

function api({
  stale, dealTypes = index.dealTypes, published = release, summary = index.summary,
  status = index.status, ownership = trends.ownership,
  industries = {
    pairings: [{ deal_count: index.summary.processed_agreements }],
    target_industries_by_year: index.dealTypes.years.map(({ year, count }) => ({ year, deal_count: count })),
  },
} = {}) {
  const responses = {
    "changelog.json": { releases: [published] },
    "agreements-summary": summary,
    "agreements-status-summary": status,
    "agreements-deal-types-summary": dealTypes,
    "agreement-trends": { ownership, industries },
    "counsel-leaderboards": { buy_side: side(leaders.buy_side), sell_side: side(leaders.sell_side) },
    taxonomy: taxonomy.taxonomy,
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
    const years = [...new Set(index.dealTypes.years.map(row => row.year))].sort((a, b) => a - b);
    expect(filingYears).toEqual(years.map(year => [year,
      index.dealTypes.years.filter(row => row.year === year).reduce((sum, row) => sum + row.count, 0),
    ]));
    const dated = index.dealTypes.years.reduce((sum, row) => sum + row.count, 0);
    expect(filingYears.reduce((sum, [, n]) => sum + n, 0)).toBe(dated);
    expect(dated).toBeLessThanOrEqual(count);
  });

  it("reconciles the three data pages, keeps the taxonomy, and excludes the other tabs and chart series", async () => {
    expect(await capture(api())).toEqual({ "agreement-index": index, ownership: trends, leaderboards: leaders, taxonomy });
  });

  it("distinguishes eligible sections, the latest index, and raw rows", async () => {
    const published = structuredClone(release);
    const counts = published.stats.row_counts;
    counts.sections = index.summary.sections + 2;
    counts.latest_sections_search = index.summary.sections + 1;
    expect((await capture(api({ published })))["agreement-index"].summary).toEqual(index.summary);
    for (const invalid of [index.summary.sections - 1, counts.sections + 1]) {
      counts.latest_sections_search = invalid;
      await expect(capture(api({ published }))).rejects.toThrow("Inconsistent section totals");
    }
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

  it("allows undated agreements and targets with unknown ownership", async () => {
    const summary = { ...index.summary, agreements: 4, processed_agreements: 3 };
    const published = { ...release, stats: { row_counts: {
      agreement_index_summary: 3, sections: summary.sections, latest_sections_search: summary.sections,
      agreement_status_summary: 1, agreement_deal_type_summary: 1,
      agreement_ownership_mix_summary: 1, agreement_ownership_deal_size_summary: 1,
      agreement_buyer_type_matrix_summary: 2,
    } } };
    // The two dated agreements have a public and an unknown target. A third
    // is undated and PE-backed. The fourth is undated and unprocessed.
    const status = {
      latest_filing_date: summary.latest_filing_date,
      years: [{ year: 2024, color: "green", count: 2 }],
      metadata_field_coverage: [{
        field: "target_type", ingested_eligible_agreements: 4, processed_eligible_agreements: 3,
        processed_covered_agreements: 1,
      }],
    };
    const dealTypes = { years: [{ year: 2024, count: 2 }] };
    const industries = { pairings: [{ deal_count: 3 }], target_industries_by_year: [{ year: 2024, deal_count: 2 }] };
    const mix = [{ year: 2024, public_deal_count: 1, private_deal_count: 0 }];
    const ownership = {
      mix_by_year: mix, deal_size_by_year: mix,
      buyer_type_matrix: trends.ownership.buyer_type_matrix.map(({ target_bucket, buyer_bucket }) => ({
        target_bucket, buyer_bucket, deal_count: buyer_bucket === "public_buyer" ? 1 : 0,
      })),
    };
    const captured = await capture(api({ summary, status, published, dealTypes, industries, ownership }));
    expect(captured.ownership.ownership).toEqual(ownership);
    expect(captured["agreement-index"].summary).toEqual(summary);
  });

  it("rejects missing annual rows even when the totals could be explained by undated agreements", async () => {
    const status = structuredClone(index.status);
    status.years.pop();
    await expect(capture(api({ status }))).rejects.toThrow("Missing status rows");
    const ownership = structuredClone(trends.ownership);
    ownership.mix_by_year.pop();
    ownership.deal_size_by_year.pop();
    await expect(capture(api({ ownership }))).rejects.toThrow("Missing ownership rows");
  });

  it("checks independent annual, all-time and ownership counts", async () => {
    const status = structuredClone(index.status);
    status.years.find(row => row.color === "green").count++;
    await expect(capture(api({ status }))).rejects.toThrow("Inconsistent totals");
    const ownership = structuredClone(trends.ownership);
    ownership.buyer_type_matrix.find(row => row.deal_count > 0).deal_count++;
    await expect(capture(api({ ownership }))).rejects.toThrow("Inconsistent classified target count");
    await expect(capture(api({ industries: { pairings: [] } }))).rejects.toThrow("Inconsistent all-time industry count");
  });

  it("counts searchable agreements even when section processing is incomplete", async () => {
    const status = structuredClone(index.status);
    const complete = status.years.find(row => row.color === "green");
    // An eligible agreement with verified XML can still be awaiting sections.
    complete.color = "yellow";
    const captured = await capture(api({ status }));
    expect(captured["agreement-index"].dealTypes).toEqual(index.dealTypes);
    for (const row of status.years) {
      if (row.year === complete.year) row.count = 0;
    }
    await expect(capture(api({ status }))).rejects.toThrow("Inconsistent totals");
  });

  it("rejects an incomplete buyer matrix even if only an empty cell is missing", async () => {
    const ownership = structuredClone(trends.ownership);
    ownership.buyer_type_matrix = ownership.buyer_type_matrix.filter(row => row.buyer_bucket !== "other");
    await expect(capture(api({ ownership }))).rejects.toThrow("Incomplete buyer matrix");
  });
});
