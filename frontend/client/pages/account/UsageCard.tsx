import type { Dispatch, RefObject, SetStateAction } from "react";
import { eyebrowClassName } from "@/components/ui/eyebrow";
import { Card } from "@/components/ui/card";
import { Label } from "@/components/ui/label";
import { Select, SelectContent, SelectItem, SelectTrigger, SelectValue } from "@/components/ui/select";
import { ToggleGroup, ToggleGroupItem } from "@/components/ui/toggle-group";
import { ChartContainer, ChartTooltip } from "@/components/ui/chart";
import { toast } from "@/hooks/use-toast";
import type { UsagePeriod } from "@/lib/auth-types";
import { CartesianGrid, Line, LineChart, XAxis, YAxis } from "recharts";
import { AUTH_WAKEUP_MESSAGE, isAuthWakeupError } from "@/lib/auth-wake";
import {
  formatUsageDay,
  formatUsageTooltipDay,
  USAGE_RANGE_LABELS,
  type UsageChartPoint,
} from "./usage-chart";

type UsageCardProps = {
  usagePeriod: UsagePeriod;
  setUsagePeriod: Dispatch<SetStateAction<UsagePeriod>>;
  usagePeriodRef: RefObject<UsagePeriod>;
  usageKeyFilter: string;
  setUsageKeyFilter: Dispatch<SetStateAction<string>>;
  usageKeyFilterRef: RefObject<string>;
  loadUsageData: (selection: { period: UsagePeriod; keyId: string }) => Promise<void>;
  usageTotal: number;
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
  usagePeriodRef,
  usageKeyFilter,
  setUsageKeyFilter,
  usageKeyFilterRef,
  loadUsageData,
  usageTotal,
  selectedUsageKeyLabel,
  usageKeyOptions,
  usageChartData,
  usageXAxisIncludesYear,
  accountDataBootstrapping,
  accountWakeLoading,
}: UsageCardProps) {
  return (
    <Card className="p-6">
      <div className="flex flex-col gap-4 lg:flex-row lg:items-end lg:justify-between">
        <div>
          <h2 className="text-xl font-semibold">Usage</h2>
          <p className="mt-1 text-sm prose-copy">
            Total in selected {USAGE_RANGE_LABELS[usagePeriod]} period:{" "}
            {usageTotal.toLocaleString()} API requests.
          </p>
          <p className="mt-1 text-xs text-muted-foreground">
            Showing: {selectedUsageKeyLabel}
          </p>
        </div>

        <div className="grid gap-3 sm:grid-cols-[auto_minmax(0,260px)] sm:items-end">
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
                usagePeriodRef.current = value;
                void loadUsageData({
                  period: value,
                  keyId: usageKeyFilterRef.current,
                }).catch((err) => {
                  if (isAuthWakeupError(err)) return;
                  toast({ title: "Failed to load usage", description: String(err) });
                });
              }}
              variant="outline"
              size="sm"
              aria-label="Usage time range"
              className="justify-start"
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
                usageKeyFilterRef.current = value;
                void loadUsageData({
                  period: usagePeriodRef.current,
                  keyId: value,
                }).catch((err) => {
                  if (isAuthWakeupError(err)) return;
                  toast({ title: "Failed to load usage", description: String(err) });
                });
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

      <div className="mt-4 rounded-lg border border-border bg-muted/20 p-3">
        {accountDataBootstrapping || accountWakeLoading ? (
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
                  tickFormatter={(value) => Number(value).toLocaleString()}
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
                            {point.count.toLocaleString()}
                          </span>
                        </div>
                        <div className="mt-1 flex items-center justify-between gap-4">
                          <span className="text-muted-foreground">
                            Cumulative ({USAGE_RANGE_LABELS[usagePeriod]})
                          </span>
                          <span className="font-mono tabular-nums text-foreground">
                            {point.cumulative.toLocaleString()}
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
          </>
        )}
      </div>
    </Card>
  );
}
