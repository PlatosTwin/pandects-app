import { lazy, useId, useMemo, useState } from "react";

import { LazyPart } from "@/components/LazyPart";
import { PageShell } from "@/components/PageShell";
import { ChartDataTable } from "@/components/ChartDataTable";
import { ChartPanel } from "@/components/ChartPanel";
import { EntityName } from "@/components/entity/EntityName";
import { PublishedFiguresNote, SlowFiguresNote } from "@/components/PublishedFiguresNote";
import { EmptyState, ErrorState } from "@/components/StateMessage";
import { Eyebrow } from "@/components/ui/eyebrow";
import { SegmentedControl } from "@/components/ui/segmented-control";
import { Skeleton } from "@/components/ui/skeleton";
import {
  Table,
  TableBody,
  TableCell,
  TableHead,
  TableHeader,
  TableRow,
} from "@/components/ui/table";
import { useIsMobile } from "@/hooks/use-mobile";
import { useCounselLeaderboards } from "@/hooks/use-insights";
import { forPublishedRelease } from "@/lib/published-release";
import figures from "@/data/leaderboards.json";
import {
  CHART_MAX_CATEGORICAL_SERIES,
  CHART_NEUTRAL_SERIES_COLOR,
  CHART_SERIES_PALETTE,
} from "@/lib/chart-palette";
import { annualShares } from "@/lib/chart-shares";
import { formatCompactCurrencyValue, formatCount } from "@/lib/format-utils";
import type { CounselLeaderboardSide } from "@shared/insights";

// The charting library is ~105 kB gzipped; load it only when the chart view
// is shown, like the Trends and Agreement Index charts.
const CounselLeaderboardChart = lazy(async () => {
  const module = await import("@/components/CounselLeaderboardChart");
  return { default: module.CounselLeaderboardChart };
});

type LeaderboardMetric = "deal_count" | "total_transaction_value";
type LeaderboardView = "table" | "chart";

type CounselSectionProps = {
  description: string;
  side: CounselLeaderboardSide | typeof figures.buy_side;
  title: string;
};

const OTHER_SERIES_KEY = "firm_other";

/**
 * The response ranks up to 15 firms, but the categorical palette has 8 hues.
 * When there are more firms than hues, the top 7 keep their own colors and
 * the rest fold into one neutral "Other" band, so no two firms share a color.
 */
function splitChartFirms<T>(rows: readonly T[]) {
  if (rows.length <= CHART_MAX_CATEGORICAL_SERIES) {
    return { named: rows, other: [] as T[] };
  }
  const namedCount = CHART_MAX_CATEGORICAL_SERIES - 1;
  return { named: rows.slice(0, namedCount), other: rows.slice(namedCount) };
}

function LeaderboardSection({ description, side, title }: CounselSectionProps) {
  const isMobile = useIsMobile();
  const [metric, setMetric] = useState<LeaderboardMetric>("deal_count");
  const [view, setView] = useState<LeaderboardView>("table");
  const [tableYear, setTableYear] = useState<string>("all");
  const descriptionId = useId();
  const basisId = useId();
  const annualId = useId();
  // The release contains only the default table. Other views require the live series.
  const live = "top_by_value" in side ? side : undefined;

  // Offer the five most recent years that actually appear in the response,
  // rather than the last five calendar years (which can have no data yet).
  const yearOptions = useMemo(
    () => [
      ...("years" in side ? side.years.slice() : side.annual.map((entry) => entry.year))
        .sort((a, b) => b - a)
        .slice(0, 5)
        .map((year) => ({
          value: String(year),
          label: String(year),
          disabled: !live,
        })),
      { value: "all", label: "All time" },
    ],
    [side, live],
  );
  const selectedAnnual = useMemo(
    () => live?.annual.find((entry) => String(entry.year) === tableYear),
    [live, tableYear],
  );
  const ranking = metric === "deal_count" ? "top_by_count" : "top_by_value";
  const tableRows = tableYear === "all"
    ? live?.[ranking] ?? side.top_by_count
    : selectedAnnual?.[ranking] ?? [];
  const chartRows = useMemo(() => live?.[ranking] ?? [], [live, ranking]);
  const chartFirms = useMemo(() => splitChartFirms(chartRows), [chartRows]);
  const chartSeries = useMemo(() => {
    const series = chartFirms.named.map((row, index) => ({
      key: `firm_${index}`,
      label: row.counsel,
      color: CHART_SERIES_PALETTE[index],
    }));
    if (chartFirms.other.length > 0) {
      const firstRank = chartFirms.named.length + 1;
      const lastRank = firstRank + chartFirms.other.length - 1;
      series.push({
        key: OTHER_SERIES_KEY,
        label: `Other (ranks ${firstRank}–${lastRank})`,
        color: CHART_NEUTRAL_SERIES_COLOR,
      });
    }
    return series;
  }, [chartFirms]);
  const chartData = useMemo(() => {
    const years = new Set<number>();
    chartRows.forEach((row) => {
      row.years.forEach((yearRow) => {
        years.add(yearRow.year);
      });
    });
    const valueFor = (row: (typeof chartRows)[number], year: number) =>
      row.years.find((item) => item.year === year)?.[metric] ?? 0;

    return Array.from(years)
      .sort((a, b) => a - b)
      .map((year) => {
        const nextRow: { year: number } & Record<string, number> = { year };
        chartFirms.named.forEach((row, index) => {
          nextRow[`firm_${index}`] = valueFor(row, year);
        });
        if (chartFirms.other.length > 0) {
          nextRow[OTHER_SERIES_KEY] = chartFirms.other.reduce(
            (sum, row) => sum + valueFor(row, year),
            0,
          );
        }
        return nextRow;
      });
  }, [chartRows, chartFirms, metric]);
  const activeView: LeaderboardView = isMobile || !live ? "table" : view;
  const metricLabel = metric === "deal_count" ? "agreement count" : "transaction value";
  const formatValue = metric === "deal_count" ? formatCount : formatCompactCurrencyValue;
  const showAnnual = (isMobile || activeView === "chart") && chartData.length > 0;
  const percentData = useMemo(
    () => showAnnual ? chartData.map(row => annualShares(row, chartSeries)) : [],
    [showAnnual, chartData, chartSeries],
  );
  const leaders = `top ${chartRows.length} firms by all-time ${metricLabel}`;
  const shareBasis = `Shares use the combined annual total for the ${leaders}. Each firm gets full credit for shared agreements.`;

  const metricOptions = [
    { value: "deal_count", label: "Count" },
    { value: "total_transaction_value", label: "Value", disabled: !live },
  ] as const;
  const viewOptions = [
    { value: "table", label: "Table" },
    { value: "chart", label: "Chart", disabled: !live },
  ] as const;

  return (
    <ChartPanel
      id={descriptionId}
      title={title}
      description={
        <span id={basisId} className="prose-copy">
          {activeView === "chart" && chartData.length > 0 ? (
            <>
              {shareBasis}
              {chartFirms.other.length > 0 && (
                <span className="sr-only"> Other combines ranks {chartFirms.named.length + 1} through {chartRows.length}.</span>
              )}
            </>
          ) : description}
        </span>
      }
      controls={
        <div className="flex max-w-full flex-wrap items-end gap-4">
          <div className="flex min-w-0 flex-col gap-1">
            <Eyebrow>Rank by</Eyebrow>
            <SegmentedControl<LeaderboardMetric>
              value={metric}
              onValueChange={setMetric}
              options={metricOptions}
              aria-label={`${title} ranking metric`}
            />
          </div>
          {!isMobile ? (
            <div className="flex flex-col gap-1">
              <Eyebrow>View</Eyebrow>
              <SegmentedControl<LeaderboardView>
                value={view}
                onValueChange={setView}
                options={viewOptions}
                aria-label={`${title} view`}
              />
            </div>
          ) : null}
        </div>
      }
    >
      <div className="space-y-4">
        {activeView === "table" ? (
          <div className="flex flex-wrap items-center gap-x-3 gap-y-1">
            <Eyebrow>Filing year</Eyebrow>
            <SegmentedControl
              value={tableYear}
              onValueChange={setTableYear}
              options={yearOptions}
              aria-label={`${title} table year`}
              size="sm"
              className="flex-wrap max-sm:w-full max-sm:*:h-9 max-sm:*:flex-1 max-sm:*:px-1 max-[380px]:grid max-[380px]:grid-cols-3"
            />
          </div>
        ) : null}

        {activeView === "table" && tableRows.length === 0 ? (
          <EmptyState
            variant="inline"
            title="No counsel leaderboard data is available for that year yet."
          />
        ) : activeView === "table" ? (
          <Table className="tabular-nums [&_td]:px-1 [&_td]:py-3 [&_th]:px-1 sm:[&_td]:px-3 sm:[&_th]:px-3">
            <caption className="sr-only">
              {title}, {tableYear === "all" ? "all time" : tableYear}
            </caption>
            <TableHeader>
              <TableRow>
                <TableHead className="w-8 text-right sm:w-12" aria-label="Rank">#</TableHead>
                <TableHead className="sm:w-[52%]">Firm</TableHead>
                <TableHead className="text-right" aria-sort={metric === "deal_count" ? "descending" : undefined}>
                  <span className="sm:hidden">Count</span>
                  <span className="hidden sm:inline">Agreements</span>
                </TableHead>
                <TableHead className="text-right" aria-sort={metric === "total_transaction_value" ? "descending" : undefined}>
                  Reported value
                </TableHead>
              </TableRow>
            </TableHeader>
            <TableBody>
              {tableRows.map((row, index) => (
                <TableRow key={row.counsel}>
                  <TableCell className="text-right text-muted-foreground">
                    {index + 1}
                  </TableCell>
                  <TableCell className="font-medium [overflow-wrap:anywhere]">
                    <EntityName kind="firm" name={row.counsel} />
                  </TableCell>
                  <TableCell className={metric === "deal_count" ? "text-right font-semibold text-primary" : "text-right"}>
                    {formatCount(row.deal_count)}
                  </TableCell>
                  <TableCell className={metric === "total_transaction_value" ? "text-right font-semibold text-primary" : "text-right"}>
                    {formatCompactCurrencyValue(row.total_transaction_value)}
                  </TableCell>
                </TableRow>
              ))}
            </TableBody>
          </Table>
        ) : chartData.length === 0 ? (
          <EmptyState variant="inline" title="No counsel leaderboard data is available yet." />
        ) : (
          // The same height as the chart, so it swaps in without a shift.
          <LazyPart name="This chart" className="h-[260px] sm:h-[320px] lg:h-[380px]">
            <CounselLeaderboardChart
              data={chartData}
              percentData={percentData}
              describedBy={`${descriptionId} ${basisId} ${annualId}`}
              firmCount={chartRows.length}
              metricLabel={metricLabel}
              series={chartSeries}
              valueFormatter={formatValue}
            />
          </LazyPart>
        )}
        {showAnnual && (
          <div className="min-w-0">
            {isMobile && <p className="text-sm text-muted-foreground">{shareBasis}</p>}
            <ChartDataTable
              id={annualId}
              summary="View annual values and shares"
              caption={`${title}, values and shares by filing year for the ${leaders}`}
              columns={["Filing year", ...chartSeries.map(item => item.label)]}
              rows={chartData.map((row, i) => ({
                label: row.year,
                values: chartSeries.map(({ key }) =>
                  `${formatValue(row[key] ?? 0)} (${percentData[i][key].toFixed(1)}%)`
                ),
              }))}
            />
          </div>
        )}
      </div>
    </ChartPanel>
  );
}

function LeaderboardsSkeleton() {
  return (
    <div className="space-y-8">
      {[0, 1].map((index) => (
        <div key={index} className="chart-panel space-y-3">
          <Skeleton className="h-7 w-48" />
          <Skeleton className="h-4 w-full max-w-2xl" />
          <Skeleton className="h-10 w-full max-w-sm" />
          <Skeleton className="h-64 w-full" />
        </div>
      ))}
    </div>
  );
}

export default function Leaderboards() {
  const { data: live, isLoading: pending, error, apiError, refetch } = useCounselLeaderboards();
  const data = live ?? forPublishedRelease(figures);
  const loading = pending && !data;

  return (
    <PageShell
      layout="data"
      title="Leaderboards"
      description={
        <span className="prose-copy">
          Rank up to 15 law firms on each side by agreement count or reported value.
          Each agreement counts separately, so one deal’s value can appear more than once.
          Agreements without a reported price contribute only to the count.
        </span>
      }
    >
      <div className="space-y-8">
        {loading ? <LeaderboardsSkeleton /> : null}

        {error && !data ? <ErrorState error={apiError ?? error} onRetry={() => void refetch()} /> : null}
        {error && data && !live ? <PublishedFiguresNote /> : null}
        <SlowFiguresNote parts={[!error && data && !live && "figures"]} />

        {data ? (
          <>
            <LeaderboardSection
              title="Buy-side counsel"
              description="The top law firms that advised acquirers."
              side={data.buy_side}
            />
            <LeaderboardSection
              title="Sell-side counsel"
              description="The top law firms that advised targets."
              side={data.sell_side}
            />
          </>
        ) : null}
      </div>
    </PageShell>
  );
}
