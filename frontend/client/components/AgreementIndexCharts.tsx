import { useMemo } from "react";
import {
  Bar,
  BarChart,
  CartesianGrid,
  XAxis,
  YAxis,
} from "recharts";

import { formatCount, formatPercent } from "@/lib/format-utils";
import { cn } from "@/lib/utils";
import { PROCESSING_STATUS_COLORS } from "@/lib/chart-palette";
import {
  SourceSplitLine,
  sourceSplitChartLabel,
  sourceSplitChartMargin,
} from "@/components/SourceSplitLine";
import {
  type ChartConfig,
  ChartContainer,
  ChartLegend,
  ChartLegendContent,
  ChartTooltip,
  ChartTooltipContent,
} from "@/components/ui/chart";

type YearRange = {
  minYear: number;
  maxYear: number;
} | null;

type ProcessingStatusRow = {
  year: number;
  processed: number;
  staged: number;
  awaiting: number;
  notPaginated: number;
};

type DealTypeChartMode = "count" | "percent";

type DealTypeSeries = {
  dealType: string;
  key: string;
  label: string;
  color: string;
  total: number;
};

type DealTypeChartRow = {
  year: number;
} & Record<string, number>;

type ProcessingStatusChartProps = {
  className?: string;
  data: ProcessingStatusRow[];
  describedBy: string;
  showSourceSplit: boolean;
  tableId: string;
  yearRange: YearRange;
  yearTicks?: number[];
};

type DealTypesChartProps = {
  className?: string;
  data: DealTypeChartRow[];
  describedBy: string;
  mode: DealTypeChartMode;
  series: DealTypeSeries[];
  showSourceSplit: boolean;
  tableId: string;
  yearRange: YearRange;
  yearTicks?: number[];
};

const PERCENT_AXIS_TICKS = [0, 25, 50, 75, 100];

export function ProcessingStatusChart({
  className,
  data,
  describedBy,
  showSourceSplit,
  tableId,
  yearRange,
  yearTicks,
}: ProcessingStatusChartProps) {
  return (
    <div
      className={cn("min-w-0", className)}
    >
      <ChartContainer
        className="h-[240px] w-full min-w-0 aspect-auto tabular-nums sm:h-[300px] lg:h-[340px]"
        config={{
          processed: {
            label: "Complete",
            color: PROCESSING_STATUS_COLORS.processed,
          },
          staged: {
            label: "Staged",
            color: PROCESSING_STATUS_COLORS.staged,
          },
          awaiting: {
            label: "Awaiting validation",
            color: PROCESSING_STATUS_COLORS.awaiting,
          },
          notPaginated: {
            label: "Not paginated",
            color: PROCESSING_STATUS_COLORS.notPaginated,
          },
        }}
        role="img"
        aria-label={sourceSplitChartLabel(
          "Stacked bar chart showing complete, staged, awaiting validation, and not paginated agreements by filing year.",
          showSourceSplit,
        )}
        aria-describedby={`${describedBy} ${tableId}`}
      >
        <BarChart data={data} margin={sourceSplitChartMargin(showSourceSplit)}>
          <CartesianGrid vertical={false} />
          <XAxis
            dataKey="year"
            type="number"
            allowDecimals={false}
            domain={yearRange ? [yearRange.minYear, yearRange.maxYear] : ["dataMin", "dataMax"]}
            padding={{ left: 20, right: 20 }}
            tickFormatter={(value) => String(value)}
            tickMargin={6}
            minTickGap={16}
            interval="preserveStartEnd"
            ticks={yearTicks}
          />
          <YAxis allowDecimals={false} tickMargin={6} width={40} />
          <ChartTooltip
            content={
              <ChartTooltipContent
                indicator="dashed"
                labelFormatter={(_, payload) => {
                  const year = payload?.[0]?.payload?.year;
                  return `Filing year ${year ?? "—"}`;
                }}
                formatter={(value, name, item) => {
                  const indicatorColor = item?.payload?.fill || item?.color;
                  const payload = item?.payload as
                    | ProcessingStatusRow
                    | undefined;
                  const processed = Number(payload?.processed ?? 0);
                  const staged = Number(payload?.staged ?? 0);
                  const awaiting = Number(payload?.awaiting ?? 0);
                  const notPaginated = Number(payload?.notPaginated ?? 0);
                  const total = processed + staged + awaiting + notPaginated;
                  const getPct = (count: number) =>
                    total > 0 ? Math.round((count / total) * 1000) / 10 : 0;
                  const countValue = Number(value);
                  const pct =
                    name === "Complete"
                      ? getPct(processed)
                      : name === "Staged"
                        ? getPct(staged)
                        : name === "Awaiting validation"
                          ? getPct(awaiting)
                          : getPct(notPaginated);

                  return (
                    <div className="grid grid-cols-[auto_minmax(0,4.5rem)_minmax(0,1fr)] items-center gap-x-3">
                      <span
                        className="inline-block h-2.5 w-2.5 shrink-0 rounded-[2px]"
                        style={
                          indicatorColor
                            ? { backgroundColor: indicatorColor }
                            : undefined
                        }
                        aria-hidden="true"
                      />
                      <span className="text-left font-medium tabular-nums text-foreground">
                        {formatCount(countValue)}
                      </span>
                      <span className="text-right text-xs tabular-nums text-muted-foreground">
                        {formatPercent(pct)}
                      </span>
                    </div>
                  );
                }}
              />
            }
          />
          <ChartLegend
            content={
              <ChartLegendContent className="flex-wrap justify-start gap-x-4 gap-y-1 sm:justify-center" />
            }
          />
          <Bar
            dataKey="processed"
            stackId="agreements"
            fill="var(--color-processed)"
            stroke="hsl(var(--card))"
            strokeWidth={1}
            name="Complete"
          />
          <Bar
            dataKey="staged"
            stackId="agreements"
            fill="var(--color-staged)"
            stroke="hsl(var(--card))"
            strokeWidth={1}
            name="Staged"
          />
          <Bar
            dataKey="awaiting"
            stackId="agreements"
            fill="var(--color-awaiting)"
            stroke="hsl(var(--card))"
            strokeWidth={1}
            name="Awaiting validation"
          />
          <Bar
            dataKey="notPaginated"
            stackId="agreements"
            fill="var(--color-notPaginated)"
            stroke="hsl(var(--card))"
            strokeWidth={1}
            name="Not paginated"
          />
          {showSourceSplit ? <SourceSplitLine /> : null}
        </BarChart>
      </ChartContainer>
    </div>
  );
}

export function DealTypesChart({
  className,
  data,
  describedBy,
  mode,
  series,
  showSourceSplit,
  tableId,
  yearRange,
  yearTicks,
}: DealTypesChartProps) {
  const chartConfig = useMemo<ChartConfig>(
    () =>
      series.reduce<ChartConfig>((acc, item) => {
        acc[item.key] = {
          label: item.label,
          color: item.color,
        };
        return acc;
      }, {}),
    [series],
  );

  const dataByYear = useMemo(
    () => new Map(data.map((row) => [row.year, row])),
    [data],
  );

  const displayData = useMemo(() => {
    if (mode === "count") return data;

    return data.map((row) => {
      const total = series.reduce(
        (sum, item) => sum + Number(row[item.key] ?? 0),
        0,
      );
      const nextRow: DealTypeChartRow = { year: row.year };
      series.forEach((item) => {
        const value = Number(row[item.key] ?? 0);
        nextRow[item.key] =
          total > 0 ? Math.round((value / total) * 1000) / 10 : 0;
      });
      return nextRow;
    });
  }, [data, mode, series]);

  return (
    <div
      className={cn("min-w-0", className)}
    >
      <ChartContainer
        className="h-[240px] w-full min-w-0 aspect-auto tabular-nums sm:h-[300px] lg:h-[340px]"
        config={chartConfig}
        role="img"
        aria-label={sourceSplitChartLabel(
          mode === "percent"
            ? "100 percent stacked bar chart showing deal type share by filing year."
            : "Stacked bar chart showing deal type counts by filing year.",
          showSourceSplit,
        )}
        aria-describedby={`${describedBy} ${tableId}`}
      >
        <BarChart
          data={displayData}
          margin={sourceSplitChartMargin(showSourceSplit)}
        >
          <CartesianGrid vertical={false} />
          <XAxis
            dataKey="year"
            type="number"
            allowDecimals={false}
            domain={yearRange ? [yearRange.minYear, yearRange.maxYear] : ["dataMin", "dataMax"]}
            padding={{ left: 20, right: 20 }}
            tickFormatter={(value) => String(value)}
            tickMargin={6}
            minTickGap={16}
            interval="preserveStartEnd"
            ticks={yearTicks}
          />
          <YAxis
            tickMargin={6}
            width={mode === "percent" ? 44 : 40}
            allowDecimals={mode !== "percent"}
            domain={mode === "percent" ? [0, 100] : undefined}
            ticks={mode === "percent" ? PERCENT_AXIS_TICKS : undefined}
            tickFormatter={(value) => {
              const numericValue = Number(value);
              if (!Number.isFinite(numericValue)) return "";
              if (mode === "percent") {
                return `${Math.round(numericValue)}%`;
              }
              return String(numericValue);
            }}
          />
          <ChartTooltip
            content={
              <ChartTooltipContent
                indicator="dashed"
                labelFormatter={(_, payload) => {
                  const year = payload?.[0]?.payload?.year;
                  return `Filing year ${year ?? "—"}`;
                }}
                formatter={(value, _name, item) => {
                  const indicatorColor = item?.payload?.fill || item?.color;
                  const payload = item?.payload as
                    | { year?: number }
                    | undefined;
                  const year = Number(payload?.year ?? NaN);
                  const dataKey =
                    typeof item.dataKey === "string" ? item.dataKey : "";
                  const rawRow = Number.isFinite(year)
                    ? dataByYear.get(year)
                    : undefined;
                  const rawCount = Number(
                    rawRow && dataKey ? (rawRow[dataKey] ?? 0) : 0,
                  );
                  const rawTotal = series.reduce(
                    (sum, currentSeries) =>
                      sum + Number(rawRow?.[currentSeries.key] ?? 0),
                    0,
                  );
                  const rawPct =
                    rawTotal > 0
                      ? Math.round((rawCount / rawTotal) * 1000) / 10
                      : 0;
                  const valueNumber = Number(value);
                  const valueLabel =
                    mode === "percent"
                      ? formatPercent(valueNumber)
                      : formatCount(rawCount);
                  const metaLabel =
                    mode === "percent"
                      ? formatCount(rawCount)
                      : formatPercent(rawPct);

                  return (
                    <div className="grid grid-cols-[auto_3rem_minmax(0,1fr)] items-center gap-x-3">
                      <span
                        className="inline-block h-2.5 w-2.5 shrink-0 rounded-[2px]"
                        style={
                          indicatorColor
                            ? { backgroundColor: indicatorColor }
                            : undefined
                        }
                        aria-hidden="true"
                      />
                      <span className="text-left font-medium tabular-nums text-foreground">
                        {valueLabel}
                      </span>
                      <span className="text-right text-xs tabular-nums text-muted-foreground">
                        {metaLabel}
                      </span>
                    </div>
                  );
                }}
              />
            }
          />
          <ChartLegend
            content={
              <ChartLegendContent className="flex-wrap justify-start gap-x-4 gap-y-1 sm:justify-center" />
            }
          />
          {series.map((item) => (
            <Bar
              key={item.key}
              dataKey={item.key}
              stackId="deal-types"
              fill={`var(--color-${item.key})`}
              stroke="hsl(var(--card))"
              strokeWidth={1}
              name={item.label}
            />
          ))}
          {showSourceSplit ? <SourceSplitLine /> : null}
        </BarChart>
      </ChartContainer>
    </div>
  );
}

export type {
  DealTypeChartMode,
  DealTypeSeries,
  ProcessingStatusRow,
};
