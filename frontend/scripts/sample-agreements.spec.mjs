import { readFileSync } from "node:fs";
import { describe, expect, it } from "vitest";
import dumps from "./published-dumps.json" with { type: "json" };
import { sampleCsv } from "./sample-agreements.mjs";

const digest = dumps.find(dump => dump.timestamp === "public_2026-12-26_21-31-56").sha256;

function page(overrides = {}, hash = digest) {
  return async url => {
    const year = Number(new URL(url).searchParams.get("year"));
    const results = Array.from({ length: 10 }, (_, i) => ({
      agreement_uuid: `00000000-0000-5000-8000-0000000${year}${i}`,
      year, filing_date: `${year}-01-02`, target: 'Company "One", Inc.', acquirer: "Buyer",
      deal_type: "merger", transaction_price_total: 1000, transaction_consideration: "cash",
      announce_date: null, close_date: null, deal_status: null, target_type: null,
      acquirer_type: null, target_industry_label: null, acquirer_industry_label: null,
      form_type: "8-K", exhibit_type: "EX-2.1", url: "https://www.sec.gov/Archives/edgar/data/example",
      ...overrides,
    }));
    return Response.json({ results, dump_version: { hash } });
  };
}

describe("public CSV sample", () => {
  it("quotes commas and quotes and keeps missing cells empty", async () => {
    const lines = (await sampleCsv(page())).trimEnd().split("\n");
    expect(lines).toHaveLength(61);
    expect(lines[1]).toContain(',"Company ""One"", Inc.",Buyer,merger,1000,cash,,,');
  });

  it.each(["=1+1", "\t+1", " @SUM(A1)", "-1+2", "one\ntwo", "one\rtwo"])(
    "rejects unsafe fields (%s)", async target => {
      await expect(sampleCsv(page({ target }))).rejects.toThrow("unsafe CSV");
    },
  );

  it("refuses a different release or duplicate records", async () => {
    await expect(sampleCsv(page({}, "different"))).rejects.toThrow("Expected 10 agreements");
    await expect(sampleCsv(page({ agreement_uuid: "repeated" }))).rejects.toThrow("UUID order");
  });

  it("ships ten unique agreements per year in the dated CSV", () => {
    const file = new URL("../public/sample/pandects-agreements-2026-12-26.csv", import.meta.url);
    const [header, ...rows] = readFileSync(file, "utf8").trimEnd().split("\n");
    expect(header.split(",")).toHaveLength(18);
    expect(rows).toHaveLength(60);
    expect(new Set(rows.map(row => row.split(",")[0])).size).toBe(60);
    for (const year of [2000, 2005, 2010, 2015, 2020, 2025]) {
      expect(rows.filter(row => row.split(",")[1] === String(year))).toHaveLength(10);
    }
  });
});
