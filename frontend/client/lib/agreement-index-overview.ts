import type {
  AgreementDealTypeYearRow,
  AgreementStatusYearRow,
} from "@shared/insights";
import {
  DEAL_TYPE_COLORS,
  DEAL_TYPE_FALLBACK_COLORS,
} from "@/lib/chart-palette";
import { formatEnumValue, formatPercent } from "@/lib/format-utils";

const DEAL_TYPE_DISPLAY_ORDER = [
  "merger",
  "stock_acquisition",
  "asset_acquisition",
  "membership_interest_purchase",
  "tender_offer",
  "unknown",
];

export type DealTypeSeries = {
  dealType: string;
  key: string;
  label: string;
  color: string;
  total: number;
};

export type StagedYearRow = {
  year: number;
  processed: number;
  staged: number;
  awaiting: number;
  notPaginated: number;
};

export type StagedTotals = {
  processed: number;
  staged: number;
  awaiting: number;
  notPaginated: number;
  total: number;
};

export type YearRange = { minYear: number; maxYear: number };

/** API counts can arrive as null or negative; both count as 0. */
export const toCount = (count: number | null | undefined) =>
  Math.max(0, Number(count || 0));

const normalizeDealType = (dealType: string | null | undefined) => {
  if (!dealType) return "unknown";
  const normalized = dealType.trim();
  return normalized.length ? normalized : "unknown";
};

const formatDealTypeLabel = (dealType: string) =>
  dealType === "unknown" ? "Unclassified" : formatEnumValue(dealType);

const dealTypeSeriesKey = (dealType: string) =>
  `dealType_${dealType.replace(/[^a-z0-9]+/gi, "_")}`;

/** Status rows folded into one row per filing year, oldest first. */
export function buildStagedChartData(
  statusSummary: AgreementStatusYearRow[],
): StagedYearRow[] {
  const yearMap = new Map<
    number,
    {
      year: number;
      processed: number;
      staged: number;
      awaiting: number;
      notPaginated: number;
    }
  >();
  statusSummary.forEach((row) => {
    const year = Number(row.year);
    if (!Number.isFinite(year)) return;
    const count = toCount(row.count);
    const entry = yearMap.get(year) ?? {
      year,
      processed: 0,
      staged: 0,
      awaiting: 0,
      notPaginated: 0,
    };
    if (row.color === "green") {
      entry.processed += count;
    } else if (row.color === "yellow") {
      entry.staged += count;
    } else if (row.color === "red") {
      entry.awaiting += count;
    } else if (row.color === "gray") {
      entry.notPaginated += count;
    }
    yearMap.set(year, entry);
  });
  return Array.from(yearMap.values()).sort((a, b) => a.year - b.year);
}

export function sumStagedTotals(stagedChartData: StagedYearRow[]): StagedTotals {
  return stagedChartData.reduce(
    (acc, row) => {
      acc.processed += row.processed;
      acc.staged += row.staged;
      acc.awaiting += row.awaiting;
      acc.notPaginated += row.notPaginated;
      acc.total +=
        row.processed + row.staged + row.awaiting + row.notPaginated;
      return acc;
    },
    { processed: 0, staged: 0, awaiting: 0, notPaginated: 0, total: 0 },
  );
}

/** The six summary tiles: four stage shares of the total, then two coverage figures. */
export function buildStagedSummaryMetrics({
  stagedTotals,
  statusSummaryMetadataCoveredAgreements,
  statusSummaryMetadataCoveragePct,
  statusSummaryTaxonomyCoveredSections,
  statusSummaryTaxonomyCoveragePct,
}: {
  stagedTotals: StagedTotals;
  statusSummaryMetadataCoveredAgreements: number | null;
  statusSummaryMetadataCoveragePct: number | null;
  statusSummaryTaxonomyCoveredSections: number | null;
  statusSummaryTaxonomyCoveragePct: number | null;
}) {
  const total = stagedTotals.total;
  const pctOfTotal = (value: number) =>
    total > 0 ? Math.round((value / total) * 1000) / 10 : 0;
  const formatPctDetail = (
    value: number | null,
    denominatorLabel: "searchable" | "sections",
  ) =>
    value === null
      ? `—% of ${denominatorLabel}`
      : `${formatPercent(value)} of ${denominatorLabel}`;
  return [
    {
      key: "staged",
      label: "Staged",
      value: stagedTotals.staged,
      detail: `${formatPercent(pctOfTotal(stagedTotals.staged))} of total`,
    },
    {
      key: "awaiting",
      label: "Awaiting validation",
      value: stagedTotals.awaiting,
      detail: `${formatPercent(pctOfTotal(stagedTotals.awaiting))} of total`,
    },
    {
      key: "processed",
      label: "Complete",
      value: stagedTotals.processed,
      detail: `${formatPercent(pctOfTotal(stagedTotals.processed))} of total`,
    },
    {
      key: "not-paginated",
      label: "Not paginated",
      value: stagedTotals.notPaginated,
      detail: `${formatPercent(pctOfTotal(stagedTotals.notPaginated))} of total`,
    },
    {
      key: "metadata-coverage",
      label: "Metadata coverage",
      value: statusSummaryMetadataCoveredAgreements ?? "—",
      detail: formatPctDetail(statusSummaryMetadataCoveragePct, "searchable"),
    },
    {
      key: "taxonomy-coverage",
      label: "Taxonomy coverage",
      value: statusSummaryTaxonomyCoveredSections ?? "—",
      detail: formatPctDetail(statusSummaryTaxonomyCoveragePct, "sections"),
    },
  ] as const;
}

/** First and last year of rows sorted by year, or null when there are none. */
export function getYearRange(rows: ReadonlyArray<{ year: number }>): YearRange | null {
  if (rows.length === 0) return null;
  const minYear = rows[0].year;
  const maxYear = rows[rows.length - 1].year;
  return { minYear, maxYear };
}

/**
 * One series per deal type: known types in display order, then the rest
 * alphabetically, each with its color and all-years total.
 */
export function buildDealTypeSeries(
  dealTypeSummary: AgreementDealTypeYearRow[],
): DealTypeSeries[] {
  const totalsByType = new Map<string, number>();
  dealTypeSummary.forEach((row) => {
    const dealType = normalizeDealType(row.deal_type);
    const count = toCount(row.count);
    totalsByType.set(dealType, (totalsByType.get(dealType) ?? 0) + count);
  });

  const orderedKnown = DEAL_TYPE_DISPLAY_ORDER.filter((dealType) =>
    totalsByType.has(dealType),
  );
  const orderedRemaining = Array.from(totalsByType.keys())
    .filter((dealType) => !DEAL_TYPE_DISPLAY_ORDER.includes(dealType))
    .sort((a, b) => a.localeCompare(b));
  const orderedDealTypes = [...orderedKnown, ...orderedRemaining];

  return orderedDealTypes.map((dealType, index) => ({
    dealType,
    key: dealTypeSeriesKey(dealType),
    label: formatDealTypeLabel(dealType),
    color:
      DEAL_TYPE_COLORS[dealType] ??
      DEAL_TYPE_FALLBACK_COLORS[index % DEAL_TYPE_FALLBACK_COLORS.length],
    total: totalsByType.get(dealType) ?? 0,
  }));
}

/** One row per filing year with a count under every series key (0 when absent). */
export function buildDealTypeChartData(
  dealTypeSeries: DealTypeSeries[],
  dealTypeSummary: AgreementDealTypeYearRow[],
) {
  const seriesByType = new Map(
    dealTypeSeries.map((series) => [series.dealType, series]),
  );
  const yearMap = new Map<
    number,
    { year: number } & Record<string, number>
  >();

  dealTypeSummary.forEach((row) => {
    const year = Number(row.year);
    if (!Number.isFinite(year)) return;
    const dealType = normalizeDealType(row.deal_type);
    const series = seriesByType.get(dealType);
    if (!series) return;
    const count = toCount(row.count);
    const entry = yearMap.get(year) ?? { year };
    entry[series.key] = (entry[series.key] ?? 0) + count;
    yearMap.set(year, entry);
  });

  const rows = Array.from(yearMap.values()).sort((a, b) => a.year - b.year);
  rows.forEach((row) => {
    dealTypeSeries.forEach((series) => {
      row[series.key] = row[series.key] ?? 0;
    });
  });
  return rows;
}

export function buildDealTypeTotals(dealTypeSeries: DealTypeSeries[]) {
  const total = dealTypeSeries.reduce((sum, series) => sum + series.total, 0);
  const metrics = dealTypeSeries.map((series) => {
    const pct =
      total > 0 ? Math.round((series.total / total) * 1000) / 10 : 0;
    return {
      key: series.key,
      label: series.label,
      value: series.total,
      pct,
    };
  });
  return { total, metrics };
}

/** Staged and awaiting-validation counts for each of the four pipeline stages. */
export function buildStageSummaryRows(statusSummary: AgreementStatusYearRow[]) {
  const stageOrder = [
    { key: "0_staging", label: "Staging" },
    { key: "1_pre_processing", label: "Pre-processing" },
    { key: "2_tagging", label: "Tagging" },
    { key: "3_xml", label: "XML validation" },
  ] as const;
  type StageKey = (typeof stageOrder)[number]["key"];
  const stageMap = new Map<
    StageKey,
    { key: StageKey; label: string; staged: number; awaiting: number }
  >(
    stageOrder.map((stage) => [
      stage.key,
      { ...stage, staged: 0, awaiting: 0 },
    ]),
  );
  statusSummary.forEach((row) => {
    const entry = stageMap.get(row.current_stage as StageKey);
    if (!entry) return;
    const count = toCount(row.count);
    if (row.color === "yellow") {
      entry.staged += count;
    } else if (row.color === "red") {
      entry.awaiting += count;
    }
  });
  return stageOrder.map((stage) => stageMap.get(stage.key)!);
}

export type StageSummaryRow = ReturnType<typeof buildStageSummaryRows>[number];

/** Agreements awaiting XML validation as a percent of all ingested agreements. */
export function computeXmlAwaitingValidationPct(
  stageSummaryRows: StageSummaryRow[],
  stagedTotals: StagedTotals,
): number | null {
  const xmlAwaitingCount =
    stageSummaryRows.find((row) => row.key === "3_xml")?.awaiting ?? 0;
  return stagedTotals.total > 0
    ? (xmlAwaitingCount / stagedTotals.total) * 100
    : null;
}
