import { useId, useMemo, useState } from "react";

import { ChartDataTable } from "@/components/ChartDataTable";
import { ChartPanel } from "@/components/ChartPanel";
import { LazyPart } from "@/components/LazyPart";
import { Badge } from "@/components/ui/badge";
import { SECTOR_CONCENTRATION_LINE_COLOR } from "@/lib/chart-palette";
import { annualShares } from "@/lib/chart-shares";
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
  AREA_CHART_HEIGHT,
  LINE_CHART_HEIGHT,
  MetricSwitch,
  SourceSplitNote,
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
  const formatComposition = compositionMetric === "deal_count" ? formatCount : formatMoney;
  const concentrationMeasure = concentrationMetric === "deal_count" ? "agreements" : "reported value";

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
    <LazyPart name="This chart" className={AREA_CHART_HEIGHT}>
      <TrendsStackedShareAreaChart
        className={inModal ? "border-0 bg-background p-0" : undefined}
        ariaLabel="100 percent stacked area chart showing target-industry composition by filing year."
        data={industryComposition.data}
        describedBy={compositionDescriptionId}
        series={industryComposition.series}
        tableId={compositionTableId}
        valueFormatter={formatComposition}
      />
    </LazyPart>
  );
  const concentrationChart = (inModal: boolean) => (
    <LazyPart name="This chart" className={LINE_CHART_HEIGHT}>
      <TrendsPercentLineChart
        className={inModal ? "border-0 bg-background p-0" : undefined}
        ariaLabel="Line chart showing the share of annual activity accounted for by the top five target industries."
        data={concentrationTrend.data}
        describedBy={concentrationDescriptionId}
        lineColor={SECTOR_CONCENTRATION_LINE_COLOR}
        tableId={concentrationTableId}
      />
    </LazyPart>
  );

  return (
    <div className="space-y-8">
      <ChartPanel
        id={compositionDescriptionId}
        title="Industry composition over time"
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
        {compositionChart(false)}
        <ChartDataTable
          id={compositionTableId}
          summary={`View annual ${compositionMetric === "deal_count" ? "agreement counts" : "transaction values"} by target industry`}
          caption={`${compositionMetric === "deal_count" ? "Agreement count" : "Total transaction value in USD"} and share by target industry and filing year`}
          columns={["Filing year", ...industryComposition.series.map(item => item.label)]}
          rows={industryComposition.data.map(row => {
            const shares = annualShares(row, industryComposition.series);
            return {
              label: row.year,
              values: industryComposition.series.map(({ key }) =>
                `${formatComposition(row[key] ?? 0)} (${formatPercent(shares[key])})`,
              ),
            };
          })}
        />
      </ChartPanel>

      <ChartPanel
        id={pairingsDescriptionId}
        title="Target industry by acquirer industry"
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
        footnote={<SourceSplitNote years={industryComposition.data} />}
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
        title="Sector concentration trend"
        description={
          <span className="prose-copy">
            Annual share of {concentrationMeasure} in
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
          {concentrationChart(false)}
          <div className="flex flex-wrap gap-2">
            {concentrationTrend.topIndustries.map((industry) => (
              <Badge key={industry} variant="metadata">
                {formatIndustryLabel(industry)}
              </Badge>
            ))}
          </div>
        </div>
        <ChartDataTable
          id={concentrationTableId}
          summary={`View annual share of ${concentrationMeasure} in the top five industries`}
          caption={`Top five target industries’ share of ${concentrationMeasure} by filing year`}
          columns={["Filing year", `Share of ${concentrationMeasure}`]}
          rows={concentrationTrend.data.map(row => ({ label: row.year, values: [formatPercent(row.share)] }))}
        />
      </ChartPanel>
    </div>
  );
}
