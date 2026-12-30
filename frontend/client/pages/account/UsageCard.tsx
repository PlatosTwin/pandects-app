import { useId, type Dispatch, type SetStateAction } from "react";
import { ChartDataTable } from "@/components/ChartDataTable";
import { ErrorState } from "@/components/StateMessage";
import { eyebrowClassName } from "@/components/ui/eyebrow";
import { Label } from "@/components/ui/label";
import { Select, SelectContent, SelectItem, SelectTrigger, SelectValue } from "@/components/ui/select";
import { ToggleGroup, ToggleGroupItem } from "@/components/ui/toggle-group";
import { ChartContainer, ChartTooltip } from "@/components/ui/chart";
import type { UsagePeriod } from "@/lib/auth-types";
import { CartesianGrid, Line, LineChart, XAxis, YAxis } from "recharts";
import { AUTH_WAKEUP_MESSAGE } from "@/lib/auth-wake";
import { formatCount } from "@/lib/format-utils";
import {
  formatUsageDay,
  formatUsageTooltipDay,
  USAGE_RANGE_LABELS,
  type UsageChartPoint,
} from "./usage-chart";

type UsageCardProps = {
  usagePeriod: UsagePeriod;
  setUsagePeriod: Dispatch<SetStateAction<UsagePeriod>>;
  usageKeyFilter: string;
  setUsageKeyFilter: Dispatch<SetStateAction<string>>;
  usageTotal: number | null;
  usageError: string | null;
  onRetry: () => void;
  selectedUsageKeyLabel: string;
  usageKeyOptions: { id: string; label: string }[];
  usageChartData: UsageChartPoint[];
  usageXAxisIncludesYear: boolean;
  accountDataBootstrapping: boolean;
  accountWakeLoading: boolean;
};

export function UsageCard({
  usagePeriod,
  setUsagePeriod,
  usageKeyFilter,
  setUsageKeyFilter,
  usageTotal,
  usageError,
  onRetry,
  selectedUsageKeyLabel,
  usageKeyOptions,
  usageChartData,
  usageXAxisIncludesYear,
  accountDataBootstrapping,
  accountWakeLoading,
}: UsageCardProps) {
  const tableId = useId();
  return (
    <section className="min-w-0 border-t border-border pt-6">
      <div className="flex flex-col gap-4 lg:flex-row lg:items-end lg:justify-between">
        <div className="min-w-0 wrap-anywhere">
          <h2>Usage</h2>
          {usageTotal !== null && (
            <p className="mt-1 text-sm prose-copy">
              Total in selected {USAGE_RANGE_LABELS[usagePeriod]} period:{" "}
              <span className="font-semibold tabular-nums text-vermilion">{formatCount(usageTotal)}</span> API requests.
            </p>
          )}
          <p className="mt-1 text-xs text-muted-foreground">
            Showing: {selectedUsageKeyLabel}
          </p>
        </div>

        <div className="grid min-w-0 grid-cols-1 gap-3 sm:grid-cols-[auto_minmax(0,260px)] sm:items-end">
          <div className="flex flex-col gap-1">
            <span className={eyebrowClassName}>
              Range
            </span>
            <ToggleGroup
              type="single"
              value={usagePeriod}
              onValueChange={(value) => {
                if (value !== "1w" && value !== "1m" && value !== "1y" && value !== "all") {
                  return;
                }
                if (value === usagePeriod) return;
                setUsagePeriod(value);
              }}
              variant="outline"
              size="sm"
              aria-label="Usage time range"
              className="flex-wrap justify-start"
            >
              <ToggleGroupItem value="1w" disabled={accountDataBootstrapping}>
                1W
              </ToggleGroupItem>
              <ToggleGroupItem value="1m" disabled={accountDataBootstrapping}>
                1M
              </ToggleGroupItem>
              <ToggleGroupItem value="1y" disabled={accountDataBootstrapping}>
                1Y
              </ToggleGroupItem>
              <ToggleGroupItem value="all" disabled={accountDataBootstrapping}>
                All
              </ToggleGroupItem>
            </ToggleGroup>
          </div>

          <div className="flex flex-col gap-1">
            <Label htmlFor="usage-key-filter" className={eyebrowClassName}>
              API key
            </Label>
            <Select
              value={usageKeyFilter}
              onValueChange={(value) => {
                if (value === usageKeyFilter) return;
                setUsageKeyFilter(value);
              }}
            >
              <SelectTrigger
                id="usage-key-filter"
                className="h-10 w-full sm:h-8"
                disabled={accountDataBootstrapping}
              >
                <SelectValue placeholder="All keys" />
              </SelectTrigger>
              <SelectContent>
                {usageKeyOptions.map((option) => (
                  <SelectItem key={option.id} value={option.id}>
                    {option.label}
                  </SelectItem>
                ))}
              </SelectContent>
            </Select>
          </div>
        </div>
      </div>

      <div className="mt-5 min-w-0">
        {usageError && (
          <ErrorState
            variant="inline"
            title={usageTotal === null ? "Usage unavailable" : "Couldn’t refresh usage"}
            body={usageError}
            onRetry={onRetry}
          />
        )}
        {usageTotal === null ? !usageError && (
          <div role="status" aria-live="polite" className="text-sm text-muted-foreground">
            {accountWakeLoading ? AUTH_WAKEUP_MESSAGE : "Loading usage…"}
          </div>
        ) : usageChartData.length === 0 ? (
          <div className="text-sm text-muted-foreground">No usage yet.</div>
        ) : (
          <>
            <ChartContainer
              className="h-[260px] w-full min-w-0 aspect-auto sm:h-[300px]"
              config={{
                requests: {
                  label: "Requests",
                  color: "hsl(var(--chart-1))",
                },
              }}
              role="img"
              aria-describedby={tableId}
              aria-label={`Usage chart for ${USAGE_RANGE_LABELS[usagePeriod]}, filtered to ${selectedUsageKeyLabel}.`}
            >
              <LineChart data={usageChartData} margin={{ top: 8, right: 20, left: 8, bottom: 0 }}>
                <CartesianGrid vertical={false} />
                <XAxis
                  dataKey="day"
                  tickFormatter={(value) =>
                    formatUsageDay(String(value), usageXAxisIncludesYear)
                  }
                  minTickGap={24}
                  tickMargin={8}
                />
                <YAxis
                  allowDecimals={false}
                  tickMargin={8}
                  width={48}
                  tickFormatter={(value) => formatCount(Number(value))}
                />
                <ChartTooltip
                  cursor={{ strokeDasharray: "4 4" }}
                  content={({ active, payload }) => {
                    if (!active || !payload?.length) return null;
                    const point = payload[0]?.payload as UsageChartPoint | undefined;
                    if (!point) return null;
                    return (
                      <div className="min-w-[180px] rounded-lg border border-border/50 bg-background px-3 py-2 text-xs shadow-overlay">
                        <div className="mb-1.5 font-medium text-foreground">
                          {formatUsageTooltipDay(point.day)}
                        </div>
                        <div className="flex items-center justify-between gap-4">
                          <span className="text-muted-foreground">Day total</span>
                          <span className="font-mono tabular-nums text-foreground">
                            {formatCount(point.count)}
                          </span>
                        </div>
                        <div className="mt-1 flex items-center justify-between gap-4">
                          <span className="text-muted-foreground">
                            Cumulative ({USAGE_RANGE_LABELS[usagePeriod]})
                          </span>
                          <span className="font-mono tabular-nums text-foreground">
                            {formatCount(point.cumulative)}
                          </span>
                        </div>
                      </div>
                    );
                  }}
                />
                <Line
                  type="monotone"
                  dataKey="count"
                  name="Requests"
                  stroke="var(--color-requests)"
                  strokeWidth={2}
                  dot={false}
                  activeDot={{ r: 4 }}
                  isAnimationActive={false}
                />
              </LineChart>
            </ChartContainer>
            <ChartDataTable
              id={tableId}
              summary="View daily requests"
              caption={`Requests for ${selectedUsageKeyLabel} over ${USAGE_RANGE_LABELS[usagePeriod]}`}
              columns={["Day (UTC)", "Requests", "Cumulative"]}
              rows={usageChartData.map(point => ({
                label: formatUsageTooltipDay(point.day),
                values: [formatCount(point.count), formatCount(point.cumulative)],
              }))}
            />
          </>
        )}
      </div>
    </section>
  );
}
