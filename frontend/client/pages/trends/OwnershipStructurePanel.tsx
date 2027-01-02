import { useId, useMemo, useState } from "react";

import type { TrendsChartSeries } from "@/components/AgreementTrendsCharts";
import { ChartDataTable } from "@/components/ChartDataTable";
import { ChartPanel } from "@/components/ChartPanel";
import { LazyPart } from "@/components/LazyPart";
import { Skeleton } from "@/components/ui/skeleton";
import { useHydrated } from "@/hooks/use-hydrated";
import { OWNERSHIP_SERIES_COLORS } from "@/lib/chart-palette";
import { annualShares } from "@/lib/chart-shares";
import { formatCount, formatPercent } from "@/lib/format-utils";
import type { AgreementTrendsResponse } from "@shared/insights";
import { TrendsHeatmapTable } from "./TrendsHeatmapTable";
import {
  buildBuyerTypeMatrix,
  buildDealSizeChartData,
  buildMixChartData,
  formatMoney,
  type HeatmapMetric,
  type OwnershipMetric,
} from "./trends-data";
import {
  AREA_CHART_HEIGHT,
  HEATMAP_METRIC_OPTIONS,
  MetricSwitch,
  SourceSplitNote,
  TrendsMedianBandChart,
  TrendsStackedShareAreaChart,
  VALUE_METRIC_OPTIONS,
} from "./trends-ui";

const OWNERSHIP_SERIES: TrendsChartSeries[] = [
  {
    key: "public",
    label: "Public targets",
    color: OWNERSHIP_SERIES_COLORS.public,
  },
  {
    key: "private",
    label: "Private targets",
    color: OWNERSHIP_SERIES_COLORS.private,
  },
];

export function OwnershipStructurePanel({
  ownership,
}: {
  ownership: AgreementTrendsResponse["ownership"];
}) {
  const [mixMetric, setMixMetric] = useState<OwnershipMetric>("deal_count");
  const hydrated = useHydrated();
  const formatMix = mixMetric === "deal_count" ? formatCount : formatMoney;
  const [matrixMetric, setMatrixMetric] = useState<HeatmapMetric>("deal_count");
  const mixDescriptionId = useId();
  const dealSizeDescriptionId = useId();
  const matrixDescriptionId = useId();
  const mixTableId = useId();
  const dealSizeTableId = useId();

  const mixChartData = useMemo(
    () => buildMixChartData(ownership, mixMetric),
    [mixMetric, ownership],
  );

  const dealSizeChartData = useMemo(
    () => buildDealSizeChartData(ownership),
    [ownership],
  );

  const matrixRows = useMemo(
    () => buildBuyerTypeMatrix(ownership, matrixMetric),
    [matrixMetric, ownership],
  );

  const mixChart = (inModal: boolean) => !hydrated ? <Skeleton className={`w-full ${AREA_CHART_HEIGHT}`} /> : (
    <LazyPart name="This chart" className={AREA_CHART_HEIGHT}>
      <TrendsStackedShareAreaChart
        className={inModal ? "border-0 bg-background p-0" : undefined}
        ariaLabel="100 percent stacked area chart showing public-target and private-target share by filing year."
        data={mixChartData}
        describedBy={mixDescriptionId}
        series={OWNERSHIP_SERIES}
        tableId={mixTableId}
        valueFormatter={formatMix}
      />
    </LazyPart>
  );
  const dealSizeChart = (inModal: boolean) => !hydrated ? <Skeleton className={`w-full ${AREA_CHART_HEIGHT}`} /> : (
    <LazyPart name="This chart" className={AREA_CHART_HEIGHT}>
      <TrendsMedianBandChart
        className={inModal ? "border-0 bg-background p-0" : undefined}
        ariaLabel="Line chart showing median reported deal size with percentile bands for public and private targets by filing year."
        data={dealSizeChartData}
        describedBy={dealSizeDescriptionId}
        tableId={dealSizeTableId}
        valueFormatter={(value) => formatMoney(value)}
      />
    </LazyPart>
  );

  return (
    <div className="space-y-8">
      <ChartPanel
        id={mixDescriptionId}
        title="Public vs. private target mix over time"
        description={
          <span className="prose-copy">Share of {mixMetric === "deal_count" ? "agreements" : "reported value"} by target type and filing year.</span>
        }
        controls={
          <MetricSwitch<OwnershipMetric>
            label="Metric"
            value={mixMetric}
            onValueChange={setMixMetric}
            options={VALUE_METRIC_OPTIONS}
            ariaLabel="Public vs. private target mix metric"
          />
        }
        mobileExpand={() => mixChart(true)}
      >
        {mixChart(false)}
        <ChartDataTable
          id={mixTableId}
          prerender
          summary={`View annual ${mixMetric === "deal_count" ? "agreement counts" : "transaction values"} by target type`}
          caption={`${mixMetric === "deal_count" ? "Agreement count" : "Total transaction value in USD"} and share by target type and filing year`}
          columns={["Filing year", "Public targets", "Public share", "Private targets", "Private share"]}
          rows={mixChartData.map(row => {
            const shares = annualShares(row, OWNERSHIP_SERIES);
            return {
              label: row.year,
              values: [formatMix(row.public), formatPercent(shares.public), formatMix(row.private), formatPercent(shares.private)],
            };
          })}
        />
      </ChartPanel>

      <ChartPanel
        id={dealSizeDescriptionId}
        title="Public vs. private deal size"
        description={
          <span className="prose-copy">
            The line shows the median positive price by filing year. Shading covers the 25th to 75th percentiles.
          </span>
        }
        mobileExpand={() => dealSizeChart(true)}
      >
        {dealSizeChart(false)}
        <ChartDataTable
          id={dealSizeTableId}
          summary="View annual medians and percentiles by target type"
          caption="Positive transaction prices in USD by target type and filing year"
          columns={[
            "Filing year", "Public 25th percentile", "Public median", "Public 75th percentile",
            "Private 25th percentile", "Private median", "Private 75th percentile",
          ]}
          rows={ownership.deal_size_by_year.map(row => ({
            label: row.year,
            // Plotting a band uses zero for a missing bound. Keep the actual observations here.
            values: [
              row.public_p25_transaction_value, row.public_median_transaction_value, row.public_p75_transaction_value,
              row.private_p25_transaction_value, row.private_median_transaction_value, row.private_p75_transaction_value,
            ].map(value => value === null ? null : formatMoney(value)),
          }))}
        />
      </ChartPanel>

      <ChartPanel
        id={matrixDescriptionId}
        title="Target type by buyer type"
        description={
          <span className="prose-copy">
            Agreement count or median positive price by target and buyer type.
          </span>
        }
        controls={
          <MetricSwitch<HeatmapMetric>
            label="Heatmap metric"
            value={matrixMetric}
            onValueChange={setMatrixMetric}
            options={HEATMAP_METRIC_OPTIONS}
            ariaLabel="Target type by buyer type metric"
          />
        }
        footnote={
          <div className="space-y-2">
            <SourceSplitNote years={ownership.mix_by_year} />
            <p>
              Private targets include PE-controlled companies. Private equity buyers include sponsors, their funds, and their acquisition vehicles. A portfolio company buying in its own name counts under its own company type.
            </p>
          </div>
        }
      >
        <TrendsHeatmapTable
          caption="Target type by buyer type heatmap"
          columnLabel="Buyer type"
          rowLabel="Target type"
          columns={matrixRows.columns.map((item) => item.label)}
          formatterLabel={
            matrixMetric === "deal_count" ? "Agreement count" : "Median value"
          }
          getCell={(rowLabel, columnLabel) => {
            const rowKey = matrixRows.rows.find((item) => item.label === rowLabel)?.key ?? "";
            const columnKey =
              matrixRows.columns.find((item) => item.label === columnLabel)?.key ?? "";
            return matrixRows.getCell(rowKey, columnKey);
          }}
          rows={matrixRows.rows.map((item) => item.label)}
        />
      </ChartPanel>
    </div>
  );
}
