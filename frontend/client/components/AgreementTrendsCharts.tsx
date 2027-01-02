import { useMemo } from "react";
import {
  Area,
  AreaChart,
  CartesianGrid,
  Line,
  LineChart,
  XAxis,
  YAxis,
} from "recharts";

import { formatPercent } from "@/lib/format-utils";
import { useIsMobile } from "@/hooks/use-mobile";
import { cn } from "@/lib/utils";
import { annualShares } from "@/lib/chart-shares";
import {
  CHART_GRID_STROKE,
  OWNERSHIP_SERIES_COLORS,
  YEAR_GRID_MAJOR_STROKE,
  YEAR_GRID_MINOR_STROKE,
  spansSourceSplit,
} from "@/lib/chart-palette";
import { getYearRange } from "@/lib/agreement-index-overview";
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
import {
  buildVerticalYearCoordinatesGenerator,
  buildYearAxisGuides,
} from "@/lib/year-axis";

export type TrendsChartSeries = {
  color: string;
  key: string;
  label: string;
};

export type TrendsStackedRow = {
  year: number;
} & Record<string, number>;

type TrendsStackedShareAreaChartProps = {
  ariaLabel: string;
  className?: string;
  data: TrendsStackedRow[];
  describedBy: string;
  series: TrendsChartSeries[];
  /** What each share is a part of, as in "25.0% of year". */
  shareOf?: string;
  tableId: string;
  valueFormatter: (value: number) => string;
};

type TrendsMedianBandChartRow = {
  year: number;
  public_low: number;
  public_band: number;
  public_median: number | null;
  private_low: number;
  private_band: number;
  private_median: number | null;
};

type TrendsMedianBandChartProps = {
  ariaLabel: string;
  className?: string;
  data: TrendsMedianBandChartRow[];
  describedBy: string;
  tableId: string;
  valueFormatter: (value: number) => string;
};

type TrendsPercentLineChartRow = {
  share: number;
  year: number;
};

type TrendsPercentLineChartProps = {
  ariaLabel: string;
  className?: string;
  data: TrendsPercentLineChartRow[];
  describedBy: string;
  lineColor: string;
  tableId: string;
};

const PERCENT_AXIS_TICKS = [0, 25, 50, 75, 100];
const MEDIAN_CHART_CONFIG = {
  public_median: {
    label: "Public targets",
    color: OWNERSHIP_SERIES_COLORS.public,
  },
  private_median: {
    label: "Private targets",
    color: OWNERSHIP_SERIES_COLORS.private,
  },
} satisfies ChartConfig;

function chartColorVar(key: string) {
  return `var(--color-${key.replace(/[^a-zA-Z0-9_-]/g, "")})`;
}

function TrendsMedianBandTooltipContent({
  active,
  payload,
  valueFormatter,
}: {
  active?: boolean;
  payload?: Array<{ payload?: TrendsMedianBandChartRow }>;
  valueFormatter: (value: number) => string;
}) {
  const row = payload?.[0]?.payload;
  if (!active || !row) {
    return null;
  }

  const renderBucket = (
    title: string,
    p25: number | null,
    median: number | null,
    p75: number | null,
  ) => (
    <div className="space-y-1">
      <div className="font-medium text-foreground">{title}</div>
      <div className="text-xs tabular-nums text-muted-foreground">
        P25 {p25 !== null ? valueFormatter(p25) : "—"} · Median{" "}
        {median !== null ? valueFormatter(median) : "—"} · P75{" "}
        {p75 !== null ? valueFormatter(p75) : "—"}
      </div>
    </div>
  );

  return (
    <div className="grid min-w-48 gap-3 rounded-lg border border-border/50 bg-background px-3 py-2 text-xs shadow-overlay">
      <div className="font-medium text-foreground">Filing year {row.year}</div>
      {renderBucket(
        "Public targets",
        row.public_median !== null ? row.public_low : null,
        row.public_median,
        row.public_median !== null ? row.public_low + row.public_band : null,
      )}
      {renderBucket(
        "Private targets",
        row.private_median !== null ? row.private_low : null,
        row.private_median,
        row.private_median !== null ? row.private_low + row.private_band : null,
      )}
    </div>
  );
}

export function TrendsStackedShareAreaChart({
  ariaLabel,
  className,
  data,
  describedBy,
  series,
  shareOf = "year",
  tableId,
  valueFormatter,
}: TrendsStackedShareAreaChartProps) {
  // Recharts subtracts the legend from the plot height. Long industry names
  // can use nearly the entire plot on a phone.
  const isMobile = useIsMobile();
  const separateLegend = isMobile && series.length > 2;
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

  const percentData = useMemo(() => data.map(row => annualShares(row, series)), [data, series]);
  const showSourceSplit = spansSourceSplit(getYearRange(data));
  const yearAxisGuides = useMemo(
    () => buildYearAxisGuides(percentData),
    [percentData],
  );

  return (
    <div className={cn("min-w-0", className)}>
      <ChartContainer
        className="h-[260px] w-full min-w-0 aspect-auto tabular-nums sm:h-[320px] lg:h-[360px]"
        config={chartConfig}
        aria-label={sourceSplitChartLabel(ariaLabel, showSourceSplit)}
        aria-describedby={`${describedBy} ${tableId}`}
      >
        <AreaChart data={percentData} margin={sourceSplitChartMargin(showSourceSplit)}>
          <CartesianGrid vertical={false} stroke={CHART_GRID_STROKE} />
          <CartesianGrid
            horizontal={false}
            stroke={YEAR_GRID_MINOR_STROKE}
            strokeDasharray="2 4"
            verticalCoordinatesGenerator={buildVerticalYearCoordinatesGenerator(
              yearAxisGuides.minorYears,
            )}
          />
          <CartesianGrid
            horizontal={false}
            stroke={YEAR_GRID_MAJOR_STROKE}
            verticalCoordinatesGenerator={buildVerticalYearCoordinatesGenerator(
              yearAxisGuides.majorYears,
            )}
          />
          <XAxis
            dataKey="year"
            type="number"
            allowDecimals={false}
            domain={["dataMin", "dataMax"]}
            ticks={yearAxisGuides.majorYears}
            tickFormatter={(value) => String(value)}
            tickMargin={6}
            minTickGap={8}
            interval={0}
          />
          <YAxis
            domain={[0, 100]}
            allowDecimals={false}
            width={44}
            tickMargin={6}
            ticks={PERCENT_AXIS_TICKS}
            tickFormatter={(value) => `${Math.round(Number(value))}%`}
          />
          <ChartTooltip
            position={isMobile ? { x: 0 } : undefined}
            wrapperStyle={isMobile ? { width: "100%" } : undefined}
            content={
              <ChartTooltipContent
                className={isMobile ? "grid-cols-1 [&>div]:min-w-0 [&>div]:grid-cols-1" : undefined}
                indicator="dashed"
                labelFormatter={(_, payload) => {
                  const year = payload?.[0]?.payload?.year;
                  return `Filing year ${year ?? "—"}`;
                }}
                formatter={(value, _name, item) => {
                  const payload = item?.payload as
                    | { year?: number }
                    | undefined;
                  const year = Number(payload?.year ?? NaN);
                  const dataKey =
                    typeof item.dataKey === "string" ? item.dataKey : "";
                  const indicatorColor = chartConfig[dataKey]?.color ?? item.color;
                  const rawRow = Number.isFinite(year) ? dataByYear.get(year) : undefined;
                  const rawValue = Number(
                    rawRow && dataKey ? (rawRow[dataKey] ?? 0) : 0,
                  );

                  return (
                    <div className="flex min-w-0 w-full max-w-[24rem] items-center gap-2 sm:gap-3">
                      <span
                        className="inline-block h-2.5 w-2.5 shrink-0 rounded-[2px]"
                        style={
                          indicatorColor
                            ? { backgroundColor: indicatorColor }
                            : undefined
                        }
                        aria-hidden="true"
                      />
                      <span className="min-w-0 flex-1 truncate text-left text-foreground">
                        {item.name}
                      </span>
                      <span className="shrink-0 text-right font-medium tabular-nums text-foreground">
                        {valueFormatter(rawValue)}
                      </span>
                      <span className="shrink-0 text-right text-xs tabular-nums text-muted-foreground">
                        {formatPercent(Number(value))}<span className="max-sm:sr-only"> of {shareOf}</span>
                      </span>
                    </div>
                  );
                }}
              />
            }
          />
          {!separateLegend && (
            <ChartLegend
              content={
                <ChartLegendContent className="flex-wrap justify-start gap-x-4 gap-y-1 sm:justify-center" />
              }
            />
          )}
          {series.map((item) => (
            <Area
              key={item.key}
              dataKey={item.key}
              type="monotone"
              stackId="share"
              stroke="hsl(var(--card))"
              strokeWidth={1}
              fill={chartColorVar(item.key)}
              fillOpacity={0.95}
              name={item.label}
              isAnimationActive={false}
            />
          ))}
          {showSourceSplit ? <SourceSplitLine /> : null}
        </AreaChart>
      </ChartContainer>
      {separateLegend && (
        <ul className="mt-3 grid gap-x-4 gap-y-2 text-xs sm:grid-cols-2">
          {series.map(({ key, color, label }) => (
            <li key={key} className="flex items-baseline gap-2 wrap-anywhere">
              <span aria-hidden="true" className="size-2 shrink-0 rounded-[2px]" style={{ backgroundColor: color }} />
              {label}
            </li>
          ))}
        </ul>
      )}
    </div>
  );
}

export function TrendsMedianBandChart({
  ariaLabel,
  className,
  data,
  describedBy,
  tableId,
  valueFormatter,
}: TrendsMedianBandChartProps) {
  const isMobile = useIsMobile();
  const showSourceSplit = spansSourceSplit(getYearRange(data));
  const yearAxisGuides = useMemo(
    () => buildYearAxisGuides(data),
    [data],
  );

  return (
    <div className={cn("min-w-0", className)}>
      <ChartContainer
        className="h-[260px] w-full min-w-0 aspect-auto tabular-nums sm:h-[320px] lg:h-[360px]"
        config={MEDIAN_CHART_CONFIG}
        aria-label={sourceSplitChartLabel(ariaLabel, showSourceSplit)}
        aria-describedby={`${describedBy} ${tableId}`}
      >
        <AreaChart data={data} margin={sourceSplitChartMargin(showSourceSplit)}>
          <CartesianGrid vertical={false} stroke={CHART_GRID_STROKE} />
          <CartesianGrid
            horizontal={false}
            stroke={YEAR_GRID_MINOR_STROKE}
            strokeDasharray="2 4"
            verticalCoordinatesGenerator={buildVerticalYearCoordinatesGenerator(
              yearAxisGuides.minorYears,
            )}
          />
          <CartesianGrid
            horizontal={false}
            stroke={YEAR_GRID_MAJOR_STROKE}
            verticalCoordinatesGenerator={buildVerticalYearCoordinatesGenerator(
              yearAxisGuides.majorYears,
            )}
          />
          <XAxis
            dataKey="year"
            type="number"
            allowDecimals={false}
            domain={["dataMin", "dataMax"]}
            ticks={yearAxisGuides.majorYears}
            tickFormatter={(value) => String(value)}
            tickMargin={6}
            minTickGap={8}
            interval={0}
          />
          <YAxis
            tickMargin={6}
            width={68}
            tickFormatter={(value) => valueFormatter(Number(value))}
          />
          <ChartTooltip
            position={isMobile ? { x: 0 } : undefined}
            wrapperStyle={isMobile ? { width: "100%" } : undefined}
            content={<TrendsMedianBandTooltipContent valueFormatter={valueFormatter} />}
          />
          <ChartLegend
            content={
              <ChartLegendContent className="flex-wrap justify-start gap-x-4 gap-y-1 sm:justify-center" />
            }
          />
          <Area
            dataKey="public_low"
            stackId="public"
            stroke="transparent"
            fill="transparent"
            name="Public targets"
            legendType="none"
            isAnimationActive={false}
          />
          <Area
            dataKey="public_band"
            stackId="public"
            stroke="transparent"
            fill="var(--color-public_median)"
            fillOpacity={0.18}
            name="Public targets"
            legendType="none"
            isAnimationActive={false}
          />
          <Area
            dataKey="private_low"
            stackId="private"
            stroke="transparent"
            fill="transparent"
            name="Private targets"
            legendType="none"
            isAnimationActive={false}
          />
          <Area
            dataKey="private_band"
            stackId="private"
            stroke="transparent"
            fill="var(--color-private_median)"
            fillOpacity={0.18}
            name="Private targets"
            legendType="none"
            isAnimationActive={false}
          />
          <Line
            dataKey="public_median"
            type="monotone"
            stroke="var(--color-public_median)"
            strokeWidth={2.5}
            dot={{ r: 3, fill: "var(--color-public_median)" }}
            activeDot={{ r: 4 }}
            connectNulls={false}
            name="Public targets"
          />
          <Line
            dataKey="private_median"
            type="monotone"
            stroke="var(--color-private_median)"
            strokeWidth={2.5}
            dot={{ r: 3, fill: "var(--color-private_median)" }}
            activeDot={{ r: 4 }}
            connectNulls={false}
            name="Private targets"
          />
          {showSourceSplit ? <SourceSplitLine /> : null}
        </AreaChart>
      </ChartContainer>
    </div>
  );
}

export function TrendsPercentLineChart({
  ariaLabel,
  className,
  data,
  describedBy,
  lineColor,
  tableId,
}: TrendsPercentLineChartProps) {
  const showSourceSplit = spansSourceSplit(getYearRange(data));
  const yearAxisGuides = useMemo(
    () => buildYearAxisGuides(data),
    [data],
  );

  return (
    <div className={cn("min-w-0", className)}>
      <ChartContainer
        className="h-[220px] w-full min-w-0 aspect-auto tabular-nums sm:h-[280px] lg:h-[320px]"
        config={{
          share: {
            label: "Share",
            color: lineColor,
          },
        }}
        aria-label={sourceSplitChartLabel(ariaLabel, showSourceSplit)}
        aria-describedby={`${describedBy} ${tableId}`}
      >
        <LineChart data={data} margin={sourceSplitChartMargin(showSourceSplit)}>
          <CartesianGrid vertical={false} stroke={CHART_GRID_STROKE} />
          <CartesianGrid
            horizontal={false}
            stroke={YEAR_GRID_MINOR_STROKE}
            strokeDasharray="2 4"
            verticalCoordinatesGenerator={buildVerticalYearCoordinatesGenerator(
              yearAxisGuides.minorYears,
            )}
          />
          <CartesianGrid
            horizontal={false}
            stroke={YEAR_GRID_MAJOR_STROKE}
            verticalCoordinatesGenerator={buildVerticalYearCoordinatesGenerator(
              yearAxisGuides.majorYears,
            )}
          />
          <XAxis
            dataKey="year"
            type="number"
            allowDecimals={false}
            domain={["dataMin", "dataMax"]}
            ticks={yearAxisGuides.majorYears}
            tickFormatter={(value) => String(value)}
            tickMargin={6}
            minTickGap={8}
            interval={0}
          />
          <YAxis
            domain={[0, 100]}
            allowDecimals={false}
            width={44}
            tickMargin={6}
            ticks={PERCENT_AXIS_TICKS}
            tickFormatter={(value) => `${Math.round(Number(value))}%`}
          />
          <ChartTooltip
            content={
              <ChartTooltipContent
                indicator="line"
                labelFormatter={(_, payload) => {
                  const year = payload?.[0]?.payload?.year;
                  return `Filing year ${year ?? "—"}`;
                }}
                formatter={(value) => (
                  <span className="font-medium tabular-nums text-foreground">
                    {formatPercent(Number(value))}
                  </span>
                )}
              />
            }
          />
          <Line
            dataKey="share"
            type="monotone"
            stroke="var(--color-share)"
            strokeWidth={2.5}
            dot={{ r: 3, fill: "var(--color-share)" }}
            activeDot={{ r: 4 }}
            name="Share"
          />
          {showSourceSplit ? <SourceSplitLine /> : null}
        </LineChart>
      </ChartContainer>
    </div>
  );
}
