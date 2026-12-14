import type { UsagePeriod } from "@/lib/auth-types";

export type UsageChartPoint = {
  day: string;
  count: number;
  cumulative: number;
};

export const USAGE_RANGE_WINDOW_DAYS: Record<Exclude<UsagePeriod, "all">, number> = {
  "1w": 7,
  "1m": 30,
  "1y": 365,
};

export const USAGE_RANGE_LABELS: Record<UsagePeriod, string> = {
  "1w": "1 week",
  "1m": "1 month",
  "1y": "1 year",
  all: "all time",
};

const usageDayTickFormatter = new Intl.DateTimeFormat(undefined, {
  month: "short",
  day: "numeric",
  timeZone: "UTC",
});

const usageDayTickWithYearFormatter = new Intl.DateTimeFormat(undefined, {
  month: "short",
  day: "numeric",
  year: "2-digit",
  timeZone: "UTC",
});

const usageDayTooltipFormatter = new Intl.DateTimeFormat(undefined, {
  month: "short",
  day: "numeric",
  year: "numeric",
  timeZone: "UTC",
});

export const USAGE_DAY_MS = 24 * 60 * 60 * 1000;

export function parseIsoDayToUtcMs(isoDay: string): number {
  const [year, month, day] = isoDay.split("-").map((part) => Number(part));
  return Date.UTC(year, month - 1, day);
}

export function formatUsageDay(isoDay: string, includeYear: boolean): string {
  const date = new Date(`${isoDay}T00:00:00Z`);
  if (Number.isNaN(date.getTime())) return isoDay;
  return includeYear
    ? usageDayTickWithYearFormatter.format(date)
    : usageDayTickFormatter.format(date);
}

export function formatUsageTooltipDay(isoDay: string): string {
  const date = new Date(`${isoDay}T00:00:00Z`);
  if (Number.isNaN(date.getTime())) return isoDay;
  return usageDayTooltipFormatter.format(date);
}

export function utcDayToIso(utcMs: number): string {
  return new Date(utcMs).toISOString().slice(0, 10);
}
