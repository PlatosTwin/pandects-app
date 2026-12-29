import { Suspense, useId, useMemo, useState } from "react";

import type { TrendsChartSeries } from "@/components/AgreementTrendsCharts";
import { ChartPanel } from "@/components/ChartPanel";
import { Table, TableBody, TableCell, TableHead, TableHeader, TableRow } from "@/components/ui/table";
import { useHydrated } from "@/hooks/use-hydrated";
import { OWNERSHIP_SERIES_COLORS } from "@/lib/chart-palette";
import { formatCount } from "@/lib/format-utils";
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
  ChartSkeleton,
  HEATMAP_METRIC_OPTIONS,
  MetricSwitch,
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

  const mixChart = (inModal: boolean) => !hydrated ? <ChartSkeleton /> : (
    <Suspense fallback={<ChartSkeleton />}>
      <TrendsStackedShareAreaChart
        className={inModal ? "border-0 bg-background p-0" : undefined}
        ariaLabel="100 percent stacked area chart showing public-target and private-target share by filing year."
        data={mixChartData}
        describedBy={mixDescriptionId}
        series={OWNERSHIP_SERIES}
        tableId={mixTableId}
        valueFormatter={formatMix}
      />
    </Suspense>
  );
  const dealSizeChart = (inModal: boolean) => !hydrated ? <ChartSkeleton /> : (
    <Suspense fallback={<ChartSkeleton />}>
      <TrendsMedianBandChart
        className={inModal ? "border-0 bg-background p-0" : undefined}
        ariaLabel="Line chart showing median reported deal size with percentile bands for public and private targets by filing year."
        data={dealSizeChartData}
        describedBy={dealSizeDescriptionId}
        tableId={dealSizeTableId}
        valueFormatter={(value) => formatMoney(value)}
      />
    </Suspense>
  );

  return (
    <div className="space-y-8">
      <ChartPanel
        id={mixDescriptionId}
        title="Public vs. Private Target Mix Over Time"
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
        <p id={mixTableId} className="sr-only">
          100 percent stacked area chart showing public-target and private-target share by filing
          year.
        </p>
        {mixChart(false)}
        <details className="text-sm">
          <summary className="w-fit cursor-pointer py-2 font-medium text-primary">
            View annual {mixMetric === "deal_count" ? "agreement counts" : "transaction values"}
          </summary>
          <Table className="tabular-nums">
            <caption className="sr-only">
              {mixMetric === "deal_count" ? "Agreement count" : "Total transaction value in USD"} by target type and filing year
            </caption>
            <TableHeader>
              <TableRow>
                <TableHead>Filing year</TableHead>
                <TableHead className="text-right">Public targets</TableHead>
                <TableHead className="text-right">Private targets</TableHead>
              </TableRow>
            </TableHeader>
            <TableBody>
              {mixChartData.map(row => (
                <TableRow key={row.year}>
                  <TableCell>{row.year}</TableCell>
                  <TableCell className="text-right">{formatMix(row.public)}</TableCell>
                  <TableCell className="text-right">{formatMix(row.private)}</TableCell>
                </TableRow>
              ))}
            </TableBody>
          </Table>
        </details>
      </ChartPanel>

      <ChartPanel
        id={dealSizeDescriptionId}
        title="Public vs. Private Deal Size"
        description={
          <span className="prose-copy">
            The line shows the median positive price by filing year. Shading covers the 25th to 75th percentiles.
          </span>
        }
        mobileExpand={() => dealSizeChart(true)}
      >
        <p id={dealSizeTableId} className="sr-only">
          Line chart showing median reported deal size with 25th to 75th percentile bands for
          public and private targets by filing year.
        </p>
        {dealSizeChart(false)}
      </ChartPanel>

      <ChartPanel
        id={matrixDescriptionId}
        title="Target Type by Buyer Type"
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
        footnote="Private targets include PE-controlled companies. Private equity buyers include sponsors, their funds, and their acquisition vehicles. A portfolio company buying in its own name counts under its own company type."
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
