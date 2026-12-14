import {
  CHART_NEUTRAL_SERIES_COLOR,
  INDUSTRY_CHART_PALETTE,
} from "@/lib/chart-palette";
import { formatCompactCurrencyValue, formatEnumValue } from "@/lib/format-utils";
import type { AgreementTrendsResponse } from "@shared/insights";

export type OwnershipMetric = "deal_count" | "total_transaction_value";
export type HeatmapMetric = "deal_count" | "median_transaction_value";

export type TrendsHeatmapCell = {
  displayValue: string;
  intensity: number;
  rawValue: number | null;
};

const INDUSTRY_COLORS = INDUSTRY_CHART_PALETTE;

export function formatMoney(value: number | null | undefined) {
  return formatCompactCurrencyValue(value ?? null);
}

export function formatCount(value: number | null | undefined) {
  return new Intl.NumberFormat("en-US", {
    maximumFractionDigits: 0,
  }).format(value ?? 0);
}

export function formatPercent(value: number) {
  return `${value.toFixed(1)}%`;
}

export function formatIndustryLabel(value: string) {
  return value === "Unspecified" ? value : formatEnumValue(value);
}

function formatBuyerBucketLabel(value: string) {
  switch (value) {
    case "public_buyer":
      return "Public buyer";
    case "private_strategic":
      return "Private strategic";
    case "private_equity":
      return "Private equity";
    default:
      return "Other";
  }
}

function formatTargetBucketLabel(value: string) {
  return value === "public" ? "Public targets" : "Private targets";
}

function buildIndustrySeriesKey(index: number) {
  return `industry_${index}`;
}

export function buildMixChartData(
  ownership: AgreementTrendsResponse["ownership"],
  mixMetric: OwnershipMetric,
) {
  return ownership.mix_by_year.map((row) => ({
    year: row.year,
    public:
      mixMetric === "deal_count"
        ? row.public_deal_count
        : row.public_total_transaction_value,
    private:
      mixMetric === "deal_count"
        ? row.private_deal_count
        : row.private_total_transaction_value,
  }));
}

/** Each band is drawn as p25 plus the p25-p75 width; a missing bound draws no band. */
export function buildDealSizeChartData(ownership: AgreementTrendsResponse["ownership"]) {
  return ownership.deal_size_by_year.map((row) => ({
    year: row.year,
    public_low: row.public_p25_transaction_value ?? 0,
    public_band:
      row.public_p25_transaction_value !== null &&
      row.public_p75_transaction_value !== null
        ? Math.max(
            0,
            row.public_p75_transaction_value - row.public_p25_transaction_value,
          )
        : 0,
    public_median: row.public_median_transaction_value,
    private_low: row.private_p25_transaction_value ?? 0,
    private_band:
      row.private_p25_transaction_value !== null &&
      row.private_p75_transaction_value !== null
        ? Math.max(
            0,
            row.private_p75_transaction_value - row.private_p25_transaction_value,
          )
        : 0,
    private_median: row.private_median_transaction_value,
  }));
}

/** Target-type rows by buyer-type columns; columns with no deals are left out. */
export function buildBuyerTypeMatrix(
  ownership: AgreementTrendsResponse["ownership"],
  matrixMetric: HeatmapMetric,
) {
  const rowKeys = ["public", "private"];
  const columnKeys = ["public_buyer", "private_strategic", "private_equity", "other"];
  const valueByKey = new Map(
    ownership.buyer_type_matrix.map((row) => [
      `${row.target_bucket}:${row.buyer_bucket}`,
      row,
    ]),
  );
  const visibleColumns = columnKeys.filter((columnKey) =>
    ownership.buyer_type_matrix.some(
      (row) => row.buyer_bucket === columnKey && row.deal_count > 0,
    ),
  );
  const maxValue = Math.max(
    0,
    ...ownership.buyer_type_matrix.map((row) =>
      matrixMetric === "deal_count"
        ? row.deal_count
        : row.median_transaction_value ?? 0,
    ),
  );

  return {
    columns: visibleColumns.map((key) => ({
      key,
      label: formatBuyerBucketLabel(key),
    })),
    rows: rowKeys.map((key) => ({
      key,
      label: formatTargetBucketLabel(key),
    })),
    getCell: (rowKey: string, columnKey: string) => {
      const row = valueByKey.get(`${rowKey}:${columnKey}`);
      const rawValue =
        matrixMetric === "deal_count"
          ? row?.deal_count ?? 0
          : row?.median_transaction_value ?? null;
      const numericValue = rawValue ?? 0;
      return {
        rawValue,
        displayValue:
          matrixMetric === "deal_count"
            ? formatCount(numericValue)
            : rawValue === null
              ? "—"
              : formatMoney(numericValue),
        intensity: maxValue > 0 ? numericValue / maxValue : 0,
      };
    },
  };
}

/** The six largest target industries by the metric, then one "Other" series. */
export function buildIndustryComposition(
  industries: AgreementTrendsResponse["industries"],
  compositionMetric: OwnershipMetric,
) {
  const totalsByIndustry = new Map<string, number>();
  industries.target_industries_by_year.forEach((row) => {
    const metricValue =
      compositionMetric === "deal_count"
        ? row.deal_count
        : row.total_transaction_value;
    totalsByIndustry.set(
      row.industry,
      (totalsByIndustry.get(row.industry) ?? 0) + metricValue,
    );
  });

  const topIndustries = Array.from(totalsByIndustry.entries())
    .sort((a, b) => b[1] - a[1] || a[0].localeCompare(b[0]))
    .slice(0, 6)
    .map(([industry]) => industry);
  const years = Array.from(
    new Set(industries.target_industries_by_year.map((row) => row.year)),
  ).sort((a, b) => a - b);

  const data = years.map((year) => {
    const nextRow: { year: number } & Record<string, number> = { year };
    let otherValue = 0;
    topIndustries.forEach((_industry, index) => {
      nextRow[buildIndustrySeriesKey(index)] = 0;
    });
    industries.target_industries_by_year
      .filter((row) => row.year === year)
      .forEach((row) => {
        const metricValue =
          compositionMetric === "deal_count"
            ? row.deal_count
            : row.total_transaction_value;
        const industryIndex = topIndustries.indexOf(row.industry);
        if (industryIndex >= 0) {
          nextRow[buildIndustrySeriesKey(industryIndex)] = metricValue;
        } else {
          otherValue += metricValue;
        }
      });
    if (otherValue > 0) {
      nextRow.Other = otherValue;
    }
    return nextRow;
  });

  const series = topIndustries.map((industry, index) => ({
    key: buildIndustrySeriesKey(index),
    label: formatIndustryLabel(industry),
    color: INDUSTRY_COLORS[index % INDUSTRY_COLORS.length],
  }));
  if (data.some((row) => Number(row.Other ?? 0) > 0)) {
    series.push({
      key: "Other",
      label: "Other",
      color: CHART_NEUTRAL_SERIES_COLOR,
    });
  }

  return { data, series };
}

/** The top five target industries by the top five acquirer industries. */
export function buildPairingsHeatmap(
  industries: AgreementTrendsResponse["industries"],
  pairingsMetric: OwnershipMetric,
) {
  const rowTotals = new Map<string, number>();
  const columnTotals = new Map<string, number>();
  const cellValues = new Map<string, number>();
  industries.pairings.forEach((row) => {
    const metricValue =
      pairingsMetric === "deal_count" ? row.deal_count : row.total_transaction_value;
    rowTotals.set(
      row.target_industry,
      (rowTotals.get(row.target_industry) ?? 0) + metricValue,
    );
    columnTotals.set(
      row.acquirer_industry,
      (columnTotals.get(row.acquirer_industry) ?? 0) + metricValue,
    );
    cellValues.set(`${row.target_industry}:${row.acquirer_industry}`, metricValue);
  });

  const rows = Array.from(rowTotals.entries())
    .sort((a, b) => b[1] - a[1] || a[0].localeCompare(b[0]))
    .slice(0, 5)
    .map(([industry]) => ({
      key: industry,
      label: formatIndustryLabel(industry),
    }));
  const columns = Array.from(columnTotals.entries())
    .sort((a, b) => b[1] - a[1] || a[0].localeCompare(b[0]))
    .slice(0, 5)
    .map(([industry]) => ({
      key: industry,
      label: formatIndustryLabel(industry),
    }));

  const maxValue = Math.max(
    0,
    ...rows.flatMap((row) =>
      columns.map(
        (column) => cellValues.get(`${row.key}:${column.key}`) ?? 0,
      ),
    ),
  );

  return {
    columns,
    rows,
    getCell: (rowKey: string, columnKey: string) => {
      const rawValue = cellValues.get(`${rowKey}:${columnKey}`) ?? 0;
      return {
        rawValue,
        displayValue:
          pairingsMetric === "deal_count"
            ? formatCount(rawValue)
            : formatMoney(rawValue),
        intensity: maxValue > 0 ? rawValue / maxValue : 0,
      };
    },
  };
}

/** Share of each year's activity in the five largest target industries overall. */
export function buildConcentrationTrend(
  industries: AgreementTrendsResponse["industries"],
  concentrationMetric: OwnershipMetric,
) {
  const totalsByIndustry = new Map<string, number>();
  industries.target_industries_by_year.forEach((row) => {
    const metricValue =
      concentrationMetric === "deal_count"
        ? row.deal_count
        : row.total_transaction_value;
    totalsByIndustry.set(
      row.industry,
      (totalsByIndustry.get(row.industry) ?? 0) + metricValue,
    );
  });
  const topIndustries = Array.from(totalsByIndustry.entries())
    .sort((a, b) => b[1] - a[1] || a[0].localeCompare(b[0]))
    .slice(0, 5)
    .map(([industry]) => industry);
  const years = Array.from(
    new Set(industries.target_industries_by_year.map((row) => row.year)),
  ).sort((a, b) => a - b);

  return {
    topIndustries,
    data: years.map((year) => {
      const rows = industries.target_industries_by_year.filter((row) => row.year === year);
      const total = rows.reduce(
        (sum, row) =>
          sum +
          (concentrationMetric === "deal_count"
            ? row.deal_count
            : row.total_transaction_value),
        0,
      );
      const topTotal = rows.reduce((sum, row) => {
        if (!topIndustries.includes(row.industry)) return sum;
        return (
          sum +
          (concentrationMetric === "deal_count"
            ? row.deal_count
            : row.total_transaction_value)
        );
      }, 0);
      return {
        year,
        share: total > 0 ? Math.round((topTotal / total) * 1000) / 10 : 0,
      };
    }),
  };
}
