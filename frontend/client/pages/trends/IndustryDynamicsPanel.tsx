import { Suspense, useId, useMemo, useState } from "react";

import { ChartPanel } from "@/components/ChartPanel";
import { Badge } from "@/components/ui/badge";
import { SECTOR_CONCENTRATION_LINE_COLOR } from "@/lib/chart-palette";
import { formatCount, formatPercent } from "@/lib/format-utils";
import type { AgreementTrendsResponse } from "@shared/insights";
import { TrendsHeatmapTable } from "./TrendsHeatmapTable";
import {
  buildConcentrationTrend,
  buildIndustryComposition,
  buildPairingsHeatmap,
  formatIndustryLabel,
  formatMoney,
  type OwnershipMetric,
} from "./trends-data";
import {
  ChartSkeleton,
  MetricSwitch,
  TrendsPercentLineChart,
  TrendsStackedShareAreaChart,
  VALUE_METRIC_OPTIONS,
} from "./trends-ui";

export function IndustryDynamicsPanel({
  industries,
}: {
  industries: AgreementTrendsResponse["industries"];
}) {
  const [compositionMetric, setCompositionMetric] =
    useState<OwnershipMetric>("deal_count");
  const [pairingsMetric, setPairingsMetric] =
    useState<OwnershipMetric>("deal_count");
  const [concentrationMetric, setConcentrationMetric] =
    useState<OwnershipMetric>("deal_count");
  const compositionDescriptionId = useId();
  const pairingsDescriptionId = useId();
  const concentrationDescriptionId = useId();
  const compositionTableId = useId();
  const concentrationTableId = useId();

  const industryComposition = useMemo(
    () => buildIndustryComposition(industries, compositionMetric),
    [compositionMetric, industries],
  );

  const pairingsHeatmap = useMemo(
    () => buildPairingsHeatmap(industries, pairingsMetric),
    [industries, pairingsMetric],
  );

  const concentrationTrend = useMemo(
    () => buildConcentrationTrend(industries, concentrationMetric),
    [concentrationMetric, industries],
  );

  const compositionChart = (inModal: boolean) => (
    <Suspense fallback={<ChartSkeleton />}>
      <TrendsStackedShareAreaChart
        className={inModal ? "border-0 bg-background p-0" : undefined}
        ariaLabel="100 percent stacked area chart showing target-industry composition by filing year."
        data={industryComposition.data}
        describedBy={compositionDescriptionId}
        series={industryComposition.series}
        tableId={compositionTableId}
        valueFormatter={compositionMetric === "deal_count" ? formatCount : formatMoney}
      />
    </Suspense>
  );
  const concentrationChart = (inModal: boolean) => (
    <Suspense fallback={<ChartSkeleton className="h-[220px] sm:h-[280px] lg:h-[320px]" />}>
      <TrendsPercentLineChart
        className={inModal ? "border-0 bg-background p-0" : undefined}
        ariaLabel="Line chart showing the share of annual activity accounted for by the top five target industries."
        data={concentrationTrend.data}
        describedBy={concentrationDescriptionId}
        lineColor={SECTOR_CONCENTRATION_LINE_COLOR}
        tableId={concentrationTableId}
      />
    </Suspense>
  );

  return (
    <div className="space-y-8">
      <ChartPanel
        id={compositionDescriptionId}
        title="Industry Composition Over Time"
        description={
          <span className="prose-copy">Share of {compositionMetric === "deal_count" ? "agreements" : "reported value"} by target industry and filing year.</span>
        }
        controls={
          <MetricSwitch<OwnershipMetric>
            label="Metric"
            value={compositionMetric}
            onValueChange={setCompositionMetric}
            options={VALUE_METRIC_OPTIONS}
            ariaLabel="Industry composition metric"
          />
        }
        mobileExpand={() => compositionChart(true)}
      >
        <p id={compositionTableId} className="sr-only">
          100 percent stacked area chart showing target-industry composition by filing year.
        </p>
        {compositionChart(false)}
      </ChartPanel>

      <ChartPanel
        id={pairingsDescriptionId}
        title="Target Industry by Acquirer Industry"
        description={
          <span className="prose-copy">
            The top five target industries and top five acquirer industries are ranked separately by{" "}
            {pairingsMetric === "deal_count" ? "agreement count" : "total transaction value"} across all years.
          </span>
        }
        controls={
          <MetricSwitch<OwnershipMetric>
            label="Heatmap metric"
            value={pairingsMetric}
            onValueChange={setPairingsMetric}
            options={VALUE_METRIC_OPTIONS}
            ariaLabel="Industry pairing metric"
          />
        }
      >
        <TrendsHeatmapTable
          caption="Target versus acquirer industry pairing heatmap"
          columnLabel="Acquirer industry"
          rowLabel="Target industry"
          columns={pairingsHeatmap.columns.map((item) => item.label)}
          formatterLabel={pairingsMetric === "deal_count" ? "Agreement count" : "Value"}
          getCell={(rowLabel, columnLabel) => {
            const rowKey = pairingsHeatmap.rows.find((item) => item.label === rowLabel)?.key ?? "";
            const columnKey =
              pairingsHeatmap.columns.find((item) => item.label === columnLabel)?.key ?? "";
            return pairingsHeatmap.getCell(rowKey, columnKey);
          }}
          rows={pairingsHeatmap.rows.map((item) => item.label)}
        />
      </ChartPanel>

      <ChartPanel
        id={concentrationDescriptionId}
        title="Sector Concentration Trend"
        description={
          <span className="prose-copy">
            Annual share of {concentrationMetric === "deal_count" ? "agreements" : "reported value"} in
            the five largest target industries across all years.
          </span>
        }
        controls={
          <MetricSwitch<OwnershipMetric>
            label="Metric"
            value={concentrationMetric}
            onValueChange={setConcentrationMetric}
            options={VALUE_METRIC_OPTIONS}
            ariaLabel="Sector concentration metric"
          />
        }
        mobileExpand={() => concentrationChart(true)}
        footnote={
          <>
            Share of these five industries in the latest year:{" "}
            <span className="font-medium tabular-nums text-foreground">
              {concentrationTrend.data.length > 0
                ? formatPercent(
                    concentrationTrend.data[concentrationTrend.data.length - 1].share,
                  )
                : "—"}
            </span>
          </>
        }
      >
        <div className="space-y-4">
          <p id={concentrationTableId} className="sr-only">
            Line chart showing the share of annual activity accounted for by the top five target
            industries.
          </p>
          {concentrationChart(false)}
          <div className="flex flex-wrap gap-2">
            {concentrationTrend.topIndustries.map((industry) => (
              <Badge key={industry} variant="metadata">
                {formatIndustryLabel(industry)}
              </Badge>
            ))}
          </div>
        </div>
      </ChartPanel>
    </div>
  );
}
