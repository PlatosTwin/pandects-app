import { lazy } from "react";

import { Eyebrow } from "@/components/ui/eyebrow";
import {
  SegmentedControl,
  type SegmentedControlOption,
} from "@/components/ui/segmented-control";
import { Skeleton } from "@/components/ui/skeleton";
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
  { value: "deal_count", label: "Deal count" },
  { value: "total_transaction_value", label: "Value" },
];
export const HEATMAP_METRIC_OPTIONS: ReadonlyArray<SegmentedControlOption<HeatmapMetric>> = [
  { value: "deal_count", label: "Deal count" },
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
    <div className="flex flex-col gap-1">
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
  return (
    <div className="rounded-lg border border-border bg-muted/20 p-3">
      <Skeleton className={`w-full ${className}`} />
    </div>
  );
}
