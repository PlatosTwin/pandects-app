import { useId, useMemo } from "react";
import { ChartDataTable } from "@/components/ChartDataTable";
import {
  Area,
  AreaChart,
  CartesianGrid,
  XAxis,
  YAxis,
} from "recharts";

import { cn } from "@/lib/utils";
import { annualShares } from "@/lib/chart-shares";
import {
  CHART_GRID_STROKE,
  YEAR_GRID_MAJOR_STROKE,
  YEAR_GRID_MINOR_STROKE,
} from "@/lib/chart-palette";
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

export type CounselLeaderboardChartSeries = {
  key: string;
  label: string;
  color: string;
};

export type CounselLeaderboardChartRow = {
  year: number;
} & Record<string, number>;

type CounselLeaderboardChartProps = {
  className?: string;
  data: CounselLeaderboardChartRow[];
  describedBy: string;
  firmCount: number;
  metricLabel: string;
  series: CounselLeaderboardChartSeries[];
  valueFormatter: (value: number) => string;
};

const PERCENT_AXIS_TICKS = [0, 25, 50, 75, 100];

export function CounselLeaderboardChart({
  className,
  data,
  describedBy,
  firmCount,
  metricLabel,
  series,
  valueFormatter,
}: CounselLeaderboardChartProps) {
  const tableId = useId();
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
  const yearAxisGuides = useMemo(
    () => buildYearAxisGuides(percentData),
    [percentData],
  );

  return (
    <div
      className={cn(
        "min-w-0",
        className,
      )}
    >
      <ChartContainer
        className="h-[260px] w-full min-w-0 aspect-auto tabular-nums sm:h-[320px] lg:h-[380px]"
        config={chartConfig}
        role="img"
        aria-label={`100 percent stacked area chart showing ${metricLabel} share by filing year for the top-ranked law firms.`}
        aria-describedby={`${describedBy} ${tableId}`}
      >
        <AreaChart data={percentData} margin={{ top: 6, right: 24, left: 8, bottom: 0 }}>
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
                indicator="dashed"
                labelFormatter={(_, payload) => {
                  const year = payload?.[0]?.payload?.year;
                  return `Filing year ${year ?? "—"}`;
                }}
                formatter={(value, name, item) => {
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
                  const rawValue = Number(
                    rawRow && dataKey ? (rawRow[dataKey] ?? 0) : 0,
                  );
                  const valueNumber = Number(value);

                  return (
                    <div className="flex w-full max-w-[24rem] items-center gap-3">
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
                        {String(name ?? "")}
                      </span>
                      <span className="shrink-0 text-right font-medium tabular-nums text-foreground">
                        {valueFormatter(rawValue)}
                      </span>
                      <span className="shrink-0 text-right text-xs tabular-nums text-muted-foreground">
                        {valueNumber.toFixed(1)}% of top {firmCount}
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
            <Area
              key={item.key}
              dataKey={item.key}
              type="monotone"
              stackId="leaderboard"
              stroke="hsl(var(--card))"
              strokeWidth={1}
              fill={`var(--color-${item.key})`}
              fillOpacity={0.95}
              name={item.label}
              isAnimationActive={false}
            />
          ))}
        </AreaChart>
      </ChartContainer>
      <ChartDataTable
        id={tableId}
        summary="View annual values and shares"
        caption={`Annual ${metricLabel} and share of the top ${firmCount} firms by filing year`}
        columns={["Filing year", ...series.map(item => item.label)]}
        rows={data.map((row, i) => ({
          label: row.year,
          values: series.map(({ key }) =>
            `${valueFormatter(row[key] ?? 0)} (${percentData[i][key].toFixed(1)}%)`
          ),
        }))}
      />
    </div>
  );
}
