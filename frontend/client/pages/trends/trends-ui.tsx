import { lazy } from "react";
import { Link } from "react-router-dom";

import { Eyebrow } from "@/components/ui/eyebrow";
import {
  SegmentedControl,
  type SegmentedControlOption,
} from "@/components/ui/segmented-control";
import { Skeleton } from "@/components/ui/skeleton";
import { getYearRange } from "@/lib/agreement-index-overview";
import { SOURCE_SPLIT_LABEL, spansSourceSplit } from "@/lib/chart-palette";
import type { HeatmapMetric, OwnershipMetric } from "./trends-data";

export const TrendsStackedShareAreaChart = lazy(async () => {
  const module = await import("@/components/AgreementTrendsCharts");
  return { default: module.TrendsStackedShareAreaChart };
});

export const TrendsMedianBandChart = lazy(async () => {
  const module = await import("@/components/AgreementTrendsCharts");
  return { default: module.TrendsMedianBandChart };
});

export const TrendsPercentLineChart = lazy(async () => {
  const module = await import("@/components/AgreementTrendsCharts");
  return { default: module.TrendsPercentLineChart };
});

export const VALUE_METRIC_OPTIONS: ReadonlyArray<SegmentedControlOption<OwnershipMetric>> = [
  { value: "deal_count", label: "Agreements" },
  { value: "total_transaction_value", label: "Value" },
];
export const HEATMAP_METRIC_OPTIONS: ReadonlyArray<SegmentedControlOption<HeatmapMetric>> = [
  { value: "deal_count", label: "Agreements" },
  { value: "median_transaction_value", label: "Median value" },
];

/** Eyebrow-labeled metric switch used in chart panel controls. */
export function MetricSwitch<T extends string>({
  label,
  value,
  onValueChange,
  options,
  ariaLabel,
}: {
  label: string;
  value: T;
  onValueChange: (value: T) => void;
  options: ReadonlyArray<SegmentedControlOption<T>>;
  ariaLabel: string;
}) {
  return (
    <div className="flex max-w-full flex-wrap items-center gap-x-3 gap-y-1">
      <Eyebrow>{label}</Eyebrow>
      <SegmentedControl<T>
        value={value}
        onValueChange={onValueChange}
        options={options}
        aria-label={ariaLabel}
      />
    </div>
  );
}

export function ChartSkeleton({ className = "h-[260px] sm:h-[320px] lg:h-[360px]" }: { className?: string }) {
  return <Skeleton className={`w-full ${className}`} />;
}

/** For a table over all years, which has no year axis for the charts' dashed line. */
export function SourceSplitNote({ years }: { years: ReadonlyArray<{ year: number }> }) {
  if (!spansSourceSplit(getYearRange(years))) return null;
  return (
    <p>
      <Link to="/sources-methods#overview" className="underline underline-offset-2 hover:text-foreground">
        {SOURCE_SPLIT_LABEL}
      </Link>
    </p>
  );
}
