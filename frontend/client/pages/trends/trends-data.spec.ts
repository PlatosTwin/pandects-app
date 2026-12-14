import { describe, expect, it } from "vitest";

import {
  CHART_NEUTRAL_SERIES_COLOR,
  INDUSTRY_CHART_PALETTE,
} from "@/lib/chart-palette";
import type { AgreementTrendsResponse } from "@shared/insights";
import {
  buildBuyerTypeMatrix,
  buildConcentrationTrend,
  buildDealSizeChartData,
  buildIndustryComposition,
  buildMixChartData,
  buildPairingsHeatmap,
  formatCount,
  formatMoney,
  formatPercent,
} from "./trends-data";

// Hand-computed expectations. The Trends page shows these numbers publicly.
type Ownership = AgreementTrendsResponse["ownership"];
type Industries = AgreementTrendsResponse["industries"];

const ownership = {
  mix_by_year: [
    {
      year: 2020,
      public_deal_count: 12,
      private_deal_count: 30,
      public_total_transaction_value: 1500,
      private_total_transaction_value: 420,
    },
  ],
  deal_size_by_year: [
    {
      year: 2020,
      public_deal_count: 12,
      private_deal_count: 30,
      public_p25_transaction_value: 100,
      public_median_transaction_value: 250,
      public_p75_transaction_value: 900,
      private_p25_transaction_value: 50,
      private_median_transaction_value: 60,
      private_p75_transaction_value: 40,
    },
    {
      year: 2021,
      public_deal_count: 0,
      private_deal_count: 4,
      public_p25_transaction_value: null,
      public_median_transaction_value: null,
      public_p75_transaction_value: 700,
      private_p25_transaction_value: 10,
      private_median_transaction_value: 20,
      private_p75_transaction_value: null,
    },
  ],
  buyer_type_matrix: [
    { target_bucket: "public", buyer_bucket: "public_buyer", deal_count: 9, median_transaction_value: 2_000_000 },
    { target_bucket: "public", buyer_bucket: "private_equity", deal_count: 3, median_transaction_value: null },
    { target_bucket: "private", buyer_bucket: "public_buyer", deal_count: 18, median_transaction_value: 400_000 },
    { target_bucket: "private", buyer_bucket: "private_strategic", deal_count: 0, median_transaction_value: 10 },
    { target_bucket: "private", buyer_bucket: "other", deal_count: 1, median_transaction_value: 9_000_000 },
  ],
} as unknown as Ownership;

const yearRows = (year: number, rows: Array<[string, number, number]>) =>
  rows.map(([industry, deal_count, total_transaction_value]) => ({
    year,
    industry,
    deal_count,
    total_transaction_value,
  }));

const industries = {
  target_industries_by_year: [
    ...yearRows(2020, [
      ["alpha", 10, 1],
      ["bravo", 8, 1],
      ["charlie", 8, 1],
      ["delta", 6, 1],
      ["real_estate", 5, 1],
      ["foxtrot", 4, 1],
      ["golf", 3, 1],
      ["hotel", 2, 1000],
    ]),
    ...yearRows(2021, [
      ["alpha", 4, 1],
      ["hotel", 9, 1],
    ]),
    ...yearRows(2022, [["alpha", 0, 0]]),
  ],
  pairings: [
    { target_industry: "tech", acquirer_industry: "x", deal_count: 7, total_transaction_value: 70 },
    { target_industry: "tech", acquirer_industry: "y", deal_count: 2, total_transaction_value: 900 },
    { target_industry: "bio", acquirer_industry: "y", deal_count: 5, total_transaction_value: 5 },
    { target_industry: "cars", acquirer_industry: "z", deal_count: 5, total_transaction_value: 1 },
    { target_industry: "dairy", acquirer_industry: "x", deal_count: 1, total_transaction_value: 0 },
    { target_industry: "eggs", acquirer_industry: "x", deal_count: 1, total_transaction_value: 3 },
    { target_industry: "farms", acquirer_industry: "w", deal_count: 1, total_transaction_value: 2 },
  ],
} as unknown as Industries;

describe("trends formatters", () => {
  it("formats counts, money and percents", () => {
    expect(formatCount(1234.5)).toBe("1,235");
    expect(formatCount(null)).toBe("0");
    expect(formatMoney(2_500_000)).toBe("$2.5M");
    expect(formatMoney(null)).toBe("—");
    expect(formatPercent(12.34)).toBe("12.3%");
  });
});

describe("ownership transforms", () => {
  it("picks the deal count or the total value for the mix chart", () => {
    expect(buildMixChartData(ownership, "deal_count")).toEqual([
      { year: 2020, public: 12, private: 30 },
    ]);
    expect(buildMixChartData(ownership, "total_transaction_value")).toEqual([
      { year: 2020, public: 1500, private: 420 },
    ]);
  });

  it("draws each percentile band from p25 with the p25-p75 width", () => {
    expect(buildDealSizeChartData(ownership)).toEqual([
      {
        year: 2020,
        public_low: 100,
        public_band: 800,
        public_median: 250,
        private_low: 50,
        private_band: 0,
        private_median: 60,
      },
      {
        year: 2021,
        public_low: 0,
        public_band: 0,
        public_median: null,
        private_low: 10,
        private_band: 0,
        private_median: 20,
      },
    ]);
  });

  it("keeps buyer columns with deals and scales cells by the largest count", () => {
    const matrix = buildBuyerTypeMatrix(ownership, "deal_count");
    expect(matrix.columns.map((column) => column.label)).toEqual([
      "Public buyer",
      "Private equity",
      "Other",
    ]);
    expect(matrix.rows.map((row) => row.label)).toEqual([
      "Public targets",
      "Private targets",
    ]);
    expect(matrix.getCell("public", "public_buyer")).toEqual({
      rawValue: 9,
      displayValue: "9",
      intensity: 0.5,
    });
    expect(matrix.getCell("public", "other")).toEqual({
      rawValue: 0,
      displayValue: "0",
      intensity: 0,
    });
  });

  it("shows median values as money and a dash for a missing median", () => {
    const matrix = buildBuyerTypeMatrix(ownership, "median_transaction_value");
    expect(matrix.getCell("private", "other")).toEqual({
      rawValue: 9_000_000,
      displayValue: "$9M",
      intensity: 1,
    });
    expect(matrix.getCell("public", "private_equity")).toEqual({
      rawValue: null,
      displayValue: "—",
      intensity: 0,
    });
    expect(matrix.getCell("public", "public_buyer").intensity).toBeCloseTo(2 / 9, 12);
  });
});

describe("industry transforms", () => {
  it("keeps the six largest industries and folds the rest into Other", () => {
    const composition = buildIndustryComposition(industries, "deal_count");
    expect(composition.series).toEqual([
      { key: "industry_0", label: "Alpha", color: INDUSTRY_CHART_PALETTE[0] },
      { key: "industry_1", label: "Hotel", color: INDUSTRY_CHART_PALETTE[1] },
      { key: "industry_2", label: "Bravo", color: INDUSTRY_CHART_PALETTE[2] },
      { key: "industry_3", label: "Charlie", color: INDUSTRY_CHART_PALETTE[3] },
      { key: "industry_4", label: "Delta", color: INDUSTRY_CHART_PALETTE[4] },
      { key: "industry_5", label: "Real Estate", color: INDUSTRY_CHART_PALETTE[5] },
      { key: "Other", label: "Other", color: CHART_NEUTRAL_SERIES_COLOR },
    ]);
    expect(composition.data).toEqual([
      {
        year: 2020,
        industry_0: 10,
        industry_1: 2,
        industry_2: 8,
        industry_3: 8,
        industry_4: 6,
        industry_5: 5,
        Other: 7,
      },
      {
        year: 2021,
        industry_0: 4,
        industry_1: 9,
        industry_2: 0,
        industry_3: 0,
        industry_4: 0,
        industry_5: 0,
      },
      {
        year: 2022,
        industry_0: 0,
        industry_1: 0,
        industry_2: 0,
        industry_3: 0,
        industry_4: 0,
        industry_5: 0,
      },
    ]);
  });

  it("keeps the five largest target and acquirer industries for pairings", () => {
    const heatmap = buildPairingsHeatmap(industries, "deal_count");
    expect(heatmap.rows.map((row) => row.key)).toEqual(["tech", "bio", "cars", "dairy", "eggs"]);
    expect(heatmap.columns.map((column) => column.key)).toEqual(["x", "y", "z", "w"]);
    expect(heatmap.getCell("tech", "x")).toEqual({ rawValue: 7, displayValue: "7", intensity: 1 });
    expect(heatmap.getCell("bio", "y").intensity).toBeCloseTo(5 / 7, 12);
    expect(heatmap.getCell("bio", "x")).toEqual({ rawValue: 0, displayValue: "0", intensity: 0 });
  });

  it("gives the top five industries' one-decimal share of each year", () => {
    const trend = buildConcentrationTrend(industries, "deal_count");
    expect(trend.topIndustries).toEqual(["alpha", "hotel", "bravo", "charlie", "delta"]);
    // 2020: (10 + 2 + 8 + 8 + 6) / 46 = 73.91%; 2021: 13 / 13; 2022 has no deals.
    expect(trend.data).toEqual([
      { year: 2020, share: 73.9 },
      { year: 2021, share: 100 },
      { year: 2022, share: 0 },
    ]);
  });

  it("ranks industries by total value in value mode", () => {
    expect(buildConcentrationTrend(industries, "total_transaction_value").topIndustries).toEqual([
      "hotel",
      "alpha",
      "bravo",
      "charlie",
      "delta",
    ]);
  });
});
