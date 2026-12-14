import { describe, expect, it } from "vitest";

import type {
  AgreementDealTypeYearRow,
  AgreementStatusYearRow,
} from "@shared/insights";
import {
  CHART_NEUTRAL_SERIES_COLOR,
  CHART_SERIES_COLORS,
} from "@/lib/chart-palette";
import {
  buildDealTypeChartData,
  buildDealTypeSeries,
  buildDealTypeTotals,
  buildStagedChartData,
  buildStagedSummaryMetrics,
  buildStageSummaryRows,
  computeXmlAwaitingValidationPct,
  getYearRange,
  sumStagedTotals,
  toCount,
} from "./agreement-index-overview";

// Hand-computed expectations. The page shows these numbers publicly.
const statusRows: AgreementStatusYearRow[] = [
  { year: 2021, color: "green", current_stage: "4_done", count: 10 },
  { year: 2020, color: "yellow", current_stage: "0_staging", count: 5 },
  { year: 2020, color: "red", current_stage: "3_xml", count: 3 },
  { year: 2021, color: "gray", current_stage: "0_staging", count: 2 },
  { year: 2021, color: "red", current_stage: "9_other", count: 7 },
  { year: 2021, color: "yellow", current_stage: "2_tagging", count: -4 },
  { year: 2020, color: "green", current_stage: "4_done", count: 20 },
];

const dealTypeRows: AgreementDealTypeYearRow[] = [
  { year: 2021, deal_type: "merger", count: 4 },
  { year: 2020, deal_type: "merger", count: 6 },
  { year: 2020, deal_type: " tender_offer ", count: 2 },
  { year: 2020, deal_type: "", count: 1 },
  { year: 2021, deal_type: "zeta", count: 3 },
  { year: 2021, deal_type: "alpha", count: 1 },
  { year: 2021, deal_type: "merger", count: -2 },
];

describe("toCount", () => {
  it("reads null, undefined and negative counts as 0", () => {
    expect(toCount(null)).toBe(0);
    expect(toCount(undefined)).toBe(0);
    expect(toCount(-1)).toBe(0);
    expect(toCount(3)).toBe(3);
  });
});

describe("processing status aggregation", () => {
  const chartData = buildStagedChartData(statusRows);
  const totals = sumStagedTotals(chartData);

  it("folds rows into one row per year, oldest first, by color", () => {
    expect(chartData).toEqual([
      { year: 2020, processed: 20, staged: 5, awaiting: 3, notPaginated: 0 },
      { year: 2021, processed: 10, staged: 0, awaiting: 7, notPaginated: 2 },
    ]);
  });

  it("sums the totals across years", () => {
    expect(totals).toEqual({
      processed: 30,
      staged: 5,
      awaiting: 10,
      notPaginated: 2,
      total: 47,
    });
  });

  it("builds the summary tiles with one-decimal shares of the total", () => {
    const metrics = buildStagedSummaryMetrics({
      stagedTotals: totals,
      statusSummaryMetadataCoveredAgreements: 1234,
      statusSummaryMetadataCoveragePct: 87.66,
      statusSummaryTaxonomyCoveredSections: null,
      statusSummaryTaxonomyCoveragePct: null,
    });
    expect(metrics.map(({ key, value, detail }) => [key, value, detail])).toEqual([
      ["staged", 5, "10.6% of total"],
      ["awaiting", 10, "21.3% of total"],
      ["processed", 30, "63.8% of total"],
      ["not-paginated", 2, "4.3% of total"],
      ["metadata-coverage", 1234, "87.7% of searchable"],
      ["taxonomy-coverage", "—", "—% of sections"],
    ]);
  });

  it("shows 0.0% shares when there are no agreements", () => {
    const metrics = buildStagedSummaryMetrics({
      stagedTotals: sumStagedTotals([]),
      statusSummaryMetadataCoveredAgreements: 0,
      statusSummaryMetadataCoveragePct: 0,
      statusSummaryTaxonomyCoveredSections: 0,
      statusSummaryTaxonomyCoveragePct: 0,
    });
    expect(metrics.map((metric) => metric.detail)).toEqual([
      "0.0% of total",
      "0.0% of total",
      "0.0% of total",
      "0.0% of total",
      "0.0% of searchable",
      "0.0% of sections",
    ]);
  });

  it("counts staged and awaiting agreements per known stage only", () => {
    expect(
      buildStageSummaryRows(statusRows).map(({ key, staged, awaiting }) => [
        key,
        staged,
        awaiting,
      ]),
    ).toEqual([
      ["0_staging", 5, 0],
      ["1_pre_processing", 0, 0],
      ["2_tagging", 0, 0],
      ["3_xml", 0, 3],
    ]);
  });

  it("gives the XML-awaiting share of all agreements, or null with none", () => {
    const stageRows = buildStageSummaryRows(statusRows);
    expect(computeXmlAwaitingValidationPct(stageRows, totals)).toBeCloseTo(
      (3 / 47) * 100,
      10,
    );
    expect(computeXmlAwaitingValidationPct(stageRows, sumStagedTotals([]))).toBeNull();
  });

  it("gives the first and last year, or null for no rows", () => {
    expect(getYearRange(chartData)).toEqual({ minYear: 2020, maxYear: 2021 });
    expect(getYearRange([])).toBeNull();
  });
});

describe("deal type aggregation", () => {
  const series = buildDealTypeSeries(dealTypeRows);

  it("orders known types first, then the rest alphabetically, with colors", () => {
    expect(
      series.map(({ dealType, key, label, color, total }) => [
        dealType,
        key,
        label,
        color,
        total,
      ]),
    ).toEqual([
      ["merger", "dealType_merger", "Merger", CHART_SERIES_COLORS.blue, 10],
      [
        "tender_offer",
        "dealType_tender_offer",
        "Tender Offer",
        CHART_SERIES_COLORS.red,
        2,
      ],
      ["unknown", "dealType_unknown", "Unclassified", CHART_NEUTRAL_SERIES_COLOR, 1],
      ["alpha", "dealType_alpha", "Alpha", CHART_SERIES_COLORS.orange, 1],
      ["zeta", "dealType_zeta", "Zeta", CHART_SERIES_COLORS.purple, 3],
    ]);
  });

  it("fills every series key in every year", () => {
    expect(buildDealTypeChartData(series, dealTypeRows)).toEqual([
      {
        year: 2020,
        dealType_merger: 6,
        dealType_tender_offer: 2,
        dealType_unknown: 1,
        dealType_alpha: 0,
        dealType_zeta: 0,
      },
      {
        year: 2021,
        dealType_merger: 4,
        dealType_tender_offer: 0,
        dealType_unknown: 0,
        dealType_alpha: 1,
        dealType_zeta: 3,
      },
    ]);
  });

  it("gives each type's one-decimal share of all deals", () => {
    const totals = buildDealTypeTotals(series);
    expect(totals.total).toBe(17);
    expect(totals.metrics.map(({ key, value, pct }) => [key, value, pct])).toEqual([
      ["dealType_merger", 10, 58.8],
      ["dealType_tender_offer", 2, 11.8],
      ["dealType_unknown", 1, 5.9],
      ["dealType_alpha", 1, 5.9],
      ["dealType_zeta", 3, 17.6],
    ]);
  });
});
